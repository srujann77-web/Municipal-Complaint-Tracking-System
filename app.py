"""Citizen Feedback Portal for Municipal Services  -  Flask application."""
import csv
import io
import json
import os
import random
import secrets
import time
import urllib.parse
import urllib.request
import uuid
from datetime import timedelta
from functools import wraps

from flask import (Flask, Response, abort, flash, g, redirect, render_template, request,
                   send_from_directory, session, url_for)
from sqlalchemy import case, func
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from ml import predictor
from models import (Complaint, Department, Feedback, Notification, Setting, StatusHistory,
                    User, db, utcnow)

BASE = os.path.dirname(os.path.abspath(__file__))
CATEGORIES = ["Garbage", "Water", "Road", "Electricity", "Drainage"]
AREAS = ["Urban", "Semi-Urban", "Rural"]
SEVERITIES = ["Low", "Medium", "High"]
STATUSES = ["Submitted", "Assigned", "In Progress", "Resolved", "Rejected"]
OPEN_STATUSES = ["Submitted", "Assigned", "In Progress"]
DEFAULT_DISTANCE = {"Urban": 3.0, "Semi-Urban": 7.0, "Rural": 12.0}
ALLOWED_UPLOADS = {"png", "jpg", "jpeg", "pdf"}
_failed_logins = {}   # key -> (count, first_failure_ts)


def create_app(test_config=None):
    app = Flask(__name__)
    os.makedirs(os.path.join(BASE, "instance"), exist_ok=True)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", "dev-only-change-me"),
        SQLALCHEMY_DATABASE_URI=os.environ.get(
            "DATABASE_URL", "sqlite:///" + os.path.join(BASE, "instance", "portal.db")),
        UPLOAD_FOLDER=os.path.join(BASE, "uploads"),
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
        RECAPTCHA_SITE_KEY=os.environ.get("RECAPTCHA_SITE_KEY", ""),
        RECAPTCHA_SECRET_KEY=os.environ.get("RECAPTCHA_SECRET_KEY", ""),
        TZ_OFFSET_MIN=330,                      # display times in IST
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        CAPTCHA_DISABLED=False,
        CSRF_DISABLED=False,
    )
    if test_config:
        app.config.update(test_config)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    db.init_app(app)

    # ------------------------------------------------------------------ helpers
    def login_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if not g.user:
                flash("Please log in to continue.", "error")
                return redirect(url_for("login", next=request.path))
            return view(*a, **kw)
        return wrapped

    def roles_required(*roles):
        def deco(view):
            @wraps(view)
            def wrapped(*a, **kw):
                if not g.user:
                    flash("Staff login required.", "error")
                    return redirect(url_for("staff_login", next=request.path))
                if g.user.role not in roles:
                    abort(403)
                return view(*a, **kw)
            return wrapped
        return deco

    def get_setting(key, default):
        s = db.session.get(Setting, key)
        return s.value if s else default

    def set_setting(key, value):
        s = db.session.get(Setting, key)
        if s:
            s.value = value
        else:
            db.session.add(Setting(key=key, value=value))

    def captcha_challenge():
        """Return a math question when reCAPTCHA keys are not configured, else None."""
        if app.config["RECAPTCHA_SECRET_KEY"] or app.config["CAPTCHA_DISABLED"]:
            return None
        a, b = random.randint(1, 9), random.randint(1, 9)
        session["_cap"] = a + b
        return f"{a} + {b}"

    def verify_captcha():
        if app.config["CAPTCHA_DISABLED"]:
            return True
        if app.config["RECAPTCHA_SECRET_KEY"]:
            token = request.form.get("g-recaptcha-response", "")
            if not token:
                return False
            payload = urllib.parse.urlencode({"secret": app.config["RECAPTCHA_SECRET_KEY"],
                                              "response": token,
                                              "remoteip": request.remote_addr or ""}).encode()
            try:
                with urllib.request.urlopen("https://www.google.com/recaptcha/api/siteverify",
                                            payload, timeout=5) as resp:
                    return bool(json.load(resp).get("success"))
            except Exception:
                return False
        expected = session.pop("_cap", None)
        return expected is not None and request.form.get("captcha_answer", "").strip() == str(expected)

    def locked_out(key):
        count, first = _failed_logins.get(key, (0, 0))
        if count >= 5 and time.time() - first < 300:
            return True
        if time.time() - first >= 300:
            _failed_logins.pop(key, None)
        return False

    def record_failure(key):
        count, first = _failed_logins.get(key, (0, time.time()))
        _failed_logins[key] = (count + 1, first)

    def new_tracking_id():
        while True:
            tid = "CMP-" + "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))
            if not Complaint.query.filter_by(tracking_id=tid).first():
                return tid

    def dept_load(dept):
        n = Complaint.query.filter(Complaint.department_id == dept.id,
                                   Complaint.status.in_(OPEN_STATUSES)).count()
        return max(5, n)       # model was trained on loads of 5-50

    def run_prediction(c, assign_hr):
        dept = c.department
        p = predictor.predict_on_time(
            c.category, c.area_type, c.severity, c.weather, dept_load(dept),
            dept.staff_available, c.distance_km, min(24.0, max(1.0, assign_hr)))
        c.on_time_prob = p
        c.priority = predictor.priority_for(p)

    def add_history(c, status, note, actor):
        db.session.add(StatusHistory(complaint=c, status=status, note=note, changed_by=actor))

    def notify(c, message):
        if c.user_id:
            db.session.add(Notification(user_id=c.user_id, complaint=c, message=message))

    def clean(name, maxlen):
        return (request.form.get(name) or "").strip()[:maxlen]

    # ------------------------------------------------------------ request hooks
    @app.before_request
    def load_user_and_check_csrf():
        uid = session.get("uid")
        g.user = db.session.get(User, uid) if uid else None
        if g.user and not g.user.active:
            session.clear()
            g.user = None
        if request.method == "POST" and not app.config["CSRF_DISABLED"]:
            token = session.get("_csrf", "")
            if not token or not secrets.compare_digest(token, request.form.get("csrf_token", "")):
                abort(400, "Your session expired or the security token was missing. Go back, reload the page and try again.")

    @app.context_processor
    def inject_globals():
        if "_csrf" not in session:
            session["_csrf"] = secrets.token_hex(16)
        unread = 0
        if g.get("user"):
            unread = Notification.query.filter_by(user_id=g.user.id, is_read=False).count()
        return dict(csrf_token=session["_csrf"], me=g.get("user"), unread=unread,
                    recaptcha_site_key=app.config["RECAPTCHA_SITE_KEY"],
                    CATEGORIES=CATEGORIES, AREAS=AREAS, SEVERITIES=SEVERITIES, STATUSES=STATUSES)

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "SAMEORIGIN"
        resp.headers["Referrer-Policy"] = "same-origin"
        return resp

    @app.template_filter("dt")
    def fmt_dt(value):
        if not value:
            return "-"
        return (value + timedelta(minutes=app.config["TZ_OFFSET_MIN"])).strftime("%d %b %Y, %H:%M")

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def http_error(e):
        msgs = {403: "You don't have access to this page.", 404: "We couldn't find that page.",
                413: "That file is too large. Attachments can be up to 5 MB."}
        text = msgs.get(e.code) or getattr(e, "description", "Something went wrong.")
        return render_template("error.html", code=e.code, message=text), e.code

    # ------------------------------------------------------------------- public
    @app.route("/")
    def index():
        total = Complaint.query.count()
        resolved = Complaint.query.filter_by(status="Resolved").count()
        avg_rating = db.session.query(func.avg(Feedback.rating)).scalar()
        return render_template("index.html", total=total, resolved=resolved,
                               avg_rating=round(avg_rating, 1) if avg_rating else None)

    # --------------------------------------------------------------------- auth
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            name, email = clean("name", 100), clean("email", 150).lower()
            pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
            err = None
            if len(name) < 2:
                err = "Enter your full name."
            elif "@" not in email or "." not in email.split("@")[-1]:
                err = "Enter a valid email address."
            elif len(pw) < 8:
                err = "Password must be at least 8 characters."
            elif pw != pw2:
                err = "Passwords do not match."
            elif User.query.filter_by(email=email).first():
                err = "An account with this email already exists."
            if err:
                flash(err, "error")
                return render_template("register.html", form=request.form)
            db.session.add(User(name=name, email=email, role="citizen",
                                password_hash=generate_password_hash(pw)))
            db.session.commit()
            flash("Account created. You can log in now.", "success")
            return redirect(url_for("login"))
        return render_template("register.html", form={})

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            email = clean("email", 150).lower()
            key = f"{request.remote_addr}|{email}"
            if locked_out(key):
                flash("Too many failed attempts. Try again in a few minutes.", "error")
                return render_template("login.html")
            user = User.query.filter_by(email=email, role="citizen").first()
            if user and user.active and check_password_hash(user.password_hash, request.form.get("password", "")):
                session.clear()
                session["uid"] = user.id
                _failed_logins.pop(key, None)
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("dashboard"))
            record_failure(key)
            flash("Incorrect email or password.", "error")
        return render_template("login.html")

    @app.route("/staff/login", methods=["GET", "POST"])
    def staff_login():
        if request.method == "POST":
            email = clean("email", 150).lower()
            key = f"{request.remote_addr}|{email}"
            if locked_out(key):
                flash("Too many failed attempts. Try again in a few minutes.", "error")
                return render_template("staff_login.html", challenge=captcha_challenge())
            if not verify_captcha():
                flash("Captcha check failed. Please try again.", "error")
                return render_template("staff_login.html", challenge=captcha_challenge())
            user = User.query.filter(User.email == email, User.role.in_(["officer", "admin"])).first()
            if user and user.active and check_password_hash(user.password_hash, request.form.get("password", "")):
                session.clear()
                session["uid"] = user.id
                _failed_logins.pop(key, None)
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("officer_dashboard"))
            record_failure(key)
            flash("Incorrect email or password.", "error")
        return render_template("staff_login.html", challenge=captcha_challenge())

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        flash("You have been logged out.", "success")
        return redirect(url_for("index"))

    # --------------------------------------------------------------- complaints
    @app.route("/complaint/new", methods=["GET", "POST"])
    def complaint_new():
        mode = request.args.get("mode") or request.form.get("mode")
        if mode not in ("anon", "user"):
            return render_template("complaint_choice.html")
        if mode == "user" and not g.user:
            flash("Log in to file a complaint under your account.", "error")
            return redirect(url_for("login", next=url_for("complaint_new", mode="user")))

        if request.method == "POST":
            category, area, sev = clean("category", 30), clean("area_type", 15), clean("severity", 10)
            desc, location = clean("description", 2000), clean("location", 200)
            err, distance = None, None
            raw_dist = clean("distance_km", 10)
            if raw_dist:
                try:
                    distance = float(raw_dist)
                    if not 0.1 <= distance <= 50:
                        raise ValueError
                except ValueError:
                    err = "Distance must be a number between 0.1 and 50 km."
            if category not in CATEGORIES or area not in AREAS or sev not in SEVERITIES:
                err = "Choose a valid category, area type and severity."
            elif len(desc) < 10:
                err = "Describe the issue in at least 10 characters."
            elif mode == "anon" and not verify_captcha():
                err = "Captcha check failed. Please try again."

            filename = None
            upload = request.files.get("attachment")
            if not err and upload and upload.filename:
                ext = upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""
                if ext not in ALLOWED_UPLOADS:
                    err = "Attachments must be PNG, JPG or PDF files."
                else:
                    filename = f"{uuid.uuid4().hex}_{secure_filename(upload.filename)}"
            if err:
                flash(err, "error")
                return render_template("complaint_form.html", mode=mode, form=request.form,
                                       challenge=captcha_challenge() if mode == "anon" else None)
            if filename:
                upload.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))

            dept = Department.query.filter_by(name=category).first()
            c = Complaint(
                tracking_id=new_tracking_id(), user_id=g.user.id if (mode == "user" and g.user) else None,
                category=category, description=desc, location=location, area_type=area, severity=sev,
                distance_km=distance if distance is not None else DEFAULT_DISTANCE[area],
                weather=get_setting("weather", "Normal"), department=dept, attachment=filename)
            db.session.add(c)
            run_prediction(c, dept.avg_assign_hr)
            add_history(c, "Submitted", "Complaint received.", "System")
            notify(c, f"Complaint {c.tracking_id} received. We'll keep you posted.")
            db.session.commit()
            return render_template("complaint_done.html", c=c)
        return render_template("complaint_form.html", mode=mode, form={},
                               challenge=captcha_challenge() if mode == "anon" else None)

    @app.route("/track")
    def track():
        tid = request.args.get("id", "").strip().upper()
        c = None
        if tid:
            c = Complaint.query.filter_by(tracking_id=tid).first()
            if not c:
                flash("No complaint found with that tracking number.", "error")
        detailed = bool(c and g.user and (c.user_id == g.user.id or g.user.is_staff))
        eta = None
        if c and c.is_open and c.on_time_prob is not None:
            eta = ("Expected to be resolved within 3 days." if c.on_time_prob >= 0.5
                   else "This one may take longer than 3 days. It has been flagged for priority attention.")
        return render_template("track.html", c=c, tid=tid, detailed=detailed, eta=eta)

    @app.route("/dashboard", methods=["GET", "POST"])
    @login_required
    def dashboard():
        if request.method == "POST":
            Notification.query.filter_by(user_id=g.user.id, is_read=False).update({"is_read": True})
            db.session.commit()
            return redirect(url_for("dashboard"))
        complaints = (Complaint.query.filter_by(user_id=g.user.id)
                      .order_by(Complaint.submitted_at.desc()).all())
        notes = (Notification.query.filter_by(user_id=g.user.id)
                 .order_by(Notification.created_at.desc()).limit(20).all())
        return render_template("dashboard.html", complaints=complaints, notes=notes)

    @app.route("/uploads/<path:filename>")
    @login_required
    def uploaded_file(filename):
        c = Complaint.query.filter_by(attachment=filename).first_or_404()
        if not (g.user.is_staff or c.user_id == g.user.id):
            abort(403)
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    @app.route("/feedback", methods=["GET", "POST"])
    def feedback():
        if request.method == "POST":
            tid, comments = clean("complaint_id", 16).upper(), clean("comments", 1000)
            try:
                rating = int(request.form.get("rating", ""))
            except ValueError:
                rating = 0
            c = None
            if tid:
                c = Complaint.query.filter_by(tracking_id=tid).first()
            if tid and not c:
                flash("That complaint number doesn't exist. Leave it blank for general feedback.", "error")
            elif not 1 <= rating <= 5:
                flash("Choose a rating from 1 to 5.", "error")
            else:
                db.session.add(Feedback(complaint=c, user_id=g.user.id if g.user else None,
                                        rating=rating, comments=comments))
                db.session.commit()
                flash("Thanks. Your feedback was recorded.", "success")
                return redirect(url_for("feedback"))
            return render_template("feedback.html", form=request.form)
        return render_template("feedback.html", form={"complaint_id": request.args.get("id", "")})

    # ------------------------------------------------------------ officer side
    @app.route("/officer")
    @roles_required("officer", "admin")
    def officer_dashboard():
        q = Complaint.query
        f = {k: request.args.get(k, "") for k in ("status", "priority", "category", "q")}
        if f["status"] in STATUSES:
            q = q.filter_by(status=f["status"])
        if f["priority"] in ("High", "Normal"):
            q = q.filter_by(priority=f["priority"])
        if f["category"] in CATEGORIES:
            q = q.filter_by(category=f["category"])
        if f["q"]:
            like = f"%{f['q'].strip()}%"
            q = q.filter(Complaint.tracking_id.ilike(like) | Complaint.description.ilike(like)
                         | Complaint.location.ilike(like))
        # Open tickets first; within those, "High" sorts before "Normal" alphabetically, oldest first.
        still_open = case((Complaint.status.in_(OPEN_STATUSES), 0), else_=1)
        complaints = q.order_by(still_open, Complaint.priority.asc(), Complaint.submitted_at.asc()).limit(300).all()
        counts = dict(db.session.query(Complaint.status, func.count()).group_by(Complaint.status).all())
        return render_template("officer_dashboard.html", complaints=complaints, f=f, counts=counts)

    @app.route("/officer/c/<int:cid>", methods=["GET", "POST"])
    @roles_required("officer", "admin")
    def officer_complaint(cid):
        c = db.session.get(Complaint, cid) or abort(404)
        if request.method == "POST":
            action, note = request.form.get("action"), clean("note", 500)
            actor = f"{g.user.name} ({g.user.role})"
            if action == "assign":
                dept = db.session.get(Department, request.form.get("department_id", type=int) or 0)
                if not dept:
                    flash("Choose a department.", "error")
                    return redirect(url_for("officer_complaint", cid=cid))
                c.department = dept
                first_time = c.assigned_at is None
                if first_time:
                    c.assigned_at = utcnow()
                if c.status == "Submitted":
                    c.status = "Assigned"
                # re-score with the real assignment delay instead of the initial estimate
                run_prediction(c, (utcnow() - c.submitted_at).total_seconds() / 3600)
                add_history(c, c.status, note or f"Assigned to {dept.name} department. "
                            f"Priority re-evaluated: {c.priority}.", actor)
                notify(c, f"Complaint {c.tracking_id} was assigned to the {dept.name} department.")
                flash(f"Assigned to {dept.name}. Priority is now {c.priority}.", "success")
            elif action == "status":
                status = request.form.get("status")
                if status not in STATUSES:
                    flash("Choose a valid status.", "error")
                    return redirect(url_for("officer_complaint", cid=cid))
                c.status = status
                if status == "Resolved":
                    c.resolved_at = utcnow()
                add_history(c, status, note or f"Status changed to {status}.", actor)
                notify(c, f"Complaint {c.tracking_id} is now: {status}.")
                flash(f"Status updated to {status}.", "success")
            db.session.commit()
            return redirect(url_for("officer_complaint", cid=cid))
        return render_template("officer_complaint.html", c=c, departments=Department.query.order_by(Department.name).all(),
                               load=dept_load(c.department) if c.department else None)

    def build_report():
        by_status = dict(db.session.query(Complaint.status, func.count()).group_by(Complaint.status).all())
        by_cat = dict(db.session.query(Complaint.category, func.count()).group_by(Complaint.category).all())
        resolved = Complaint.query.filter(Complaint.resolved_at.isnot(None)).all()
        hours = [(r.resolved_at - r.submitted_at).total_seconds() / 3600 for r in resolved]
        within3 = sum(1 for h in hours if h <= 72)
        avg_rating = db.session.query(func.avg(Feedback.rating)).scalar()
        dept_rows = []
        for d in Department.query.order_by(Department.name):
            open_n = Complaint.query.filter(Complaint.department_id == d.id, Complaint.status.in_(OPEN_STATUSES)).count()
            done_n = Complaint.query.filter_by(department_id=d.id, status="Resolved").count()
            dept_rows.append((d.name, open_n, done_n, d.staff_available))
        return dict(total=Complaint.query.count(), by_status=by_status, by_cat=by_cat,
                    avg_hours=round(sum(hours) / len(hours), 1) if hours else None,
                    pct_within3=round(100 * within3 / len(hours)) if hours else None,
                    avg_rating=round(avg_rating, 2) if avg_rating else None,
                    high_open=Complaint.query.filter(Complaint.priority == "High",
                                                     Complaint.status.in_(OPEN_STATUSES)).count(),
                    dept_rows=dept_rows)

    @app.route("/officer/reports")
    @roles_required("officer", "admin")
    def reports():
        return render_template("reports.html", r=build_report())

    @app.route("/officer/export.csv")
    @roles_required("officer", "admin")
    def export_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["tracking_id", "category", "area", "severity", "status", "priority",
                    "on_time_probability", "department", "submitted_at", "resolved_at", "anonymous"])
        for c in Complaint.query.order_by(Complaint.submitted_at):
            w.writerow([c.tracking_id, c.category, c.area_type, c.severity, c.status, c.priority,
                        round(c.on_time_prob, 3) if c.on_time_prob is not None else "",
                        c.department.name if c.department else "", c.submitted_at, c.resolved_at or "",
                        "yes" if c.user_id is None else "no"])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=complaints.csv"})

    # --------------------------------------------------------------- admin side
    @app.route("/admin/users", methods=["GET", "POST"])
    @roles_required("admin")
    def admin_users():
        if request.method == "POST":
            action = request.form.get("action")
            if action == "create_staff":
                name, email, pw = clean("name", 100), clean("email", 150).lower(), request.form.get("password", "")
                role = request.form.get("role")
                dept_id = request.form.get("department_id", type=int)
                if len(name) < 2 or "@" not in email or len(pw) < 8 or role not in ("officer", "admin"):
                    flash("Enter a name, valid email, role and a password of 8+ characters.", "error")
                elif User.query.filter_by(email=email).first():
                    flash("That email is already registered.", "error")
                else:
                    db.session.add(User(name=name, email=email, role=role, department_id=dept_id or None,
                                        password_hash=generate_password_hash(pw)))
                    db.session.commit()
                    flash(f"{role.title()} account created for {name}.", "success")
            elif action == "toggle":
                u = db.session.get(User, request.form.get("user_id", type=int) or 0)
                if not u:
                    abort(404)
                if u.id == g.user.id:
                    flash("You can't deactivate your own account.", "error")
                else:
                    u.active = not u.active
                    db.session.commit()
                    flash(f"{u.name} is now {'active' if u.active else 'deactivated'}.", "success")
            return redirect(url_for("admin_users"))
        users = User.query.order_by(User.role, User.name).all()
        return render_template("admin_users.html", users=users, departments=Department.query.order_by(Department.name).all())

    @app.route("/admin/system", methods=["GET", "POST"])
    @roles_required("admin")
    def admin_system():
        if request.method == "POST":
            action = request.form.get("action")
            if action == "settings":
                weather = request.form.get("weather")
                if weather in ("Normal", "Rainy"):
                    set_setting("weather", weather)
                for d in Department.query.all():
                    staff = request.form.get(f"staff_{d.id}", type=int)
                    delay = request.form.get(f"assign_{d.id}", type=float)
                    if staff is not None and 1 <= staff <= 200:
                        d.staff_available = staff
                    if delay is not None and 0.5 <= delay <= 48:
                        d.avg_assign_hr = delay
                db.session.commit()
                flash("System settings saved.", "success")
            elif action == "retrain":
                from ml import train_model
                train_model.train()
                predictor.reload_model()
                flash("Model retrained and reloaded.", "success")
            return redirect(url_for("admin_system"))
        return render_template("admin_system.html", weather=get_setting("weather", "Normal"),
                               departments=Department.query.order_by(Department.name).all(),
                               m=predictor.metrics())

    # -------------------------------------------------------------- bootstrap/CLI
    def bootstrap():
        db.create_all()
        for name in CATEGORIES:
            if not Department.query.filter_by(name=name).first():
                db.session.add(Department(name=name, staff_available=random.randint(6, 14)))
        db.session.commit()
        admin_email = os.environ.get("ADMIN_EMAIL", "admin@portal.local").lower()
        if not User.query.filter_by(role="admin").first():
            pw = os.environ.get("ADMIN_PASSWORD", "Admin@12345")
            db.session.add(User(name="System Admin", email=admin_email, role="admin",
                                password_hash=generate_password_hash(pw)))
            db.session.add(User(name="Demo Officer", email="officer@portal.local", role="officer",
                                password_hash=generate_password_hash("Officer@12345")))
            db.session.commit()
            print(f"[setup] Created admin {admin_email} and officer officer@portal.local (see README for passwords)")

    with app.app_context():
        bootstrap()

    @app.cli.command("train-model")
    def cli_train():
        """Retrain the Random Forest and print metrics."""
        from ml import train_model
        rep = train_model.train()
        for name, m in rep["models"].items():
            print(f"{name:20s} accuracy={m['accuracy']:.3f} f1={m['f1']:.3f}")

    @app.cli.command("seed-demo")
    def cli_seed():
        """Fill the database with ~80 realistic demo complaints, ratings and a demo citizen."""
        rng = random.Random(7)
        if not User.query.filter_by(email="demo@portal.local").first():
            db.session.add(User(name="Demo Citizen", email="demo@portal.local", role="citizen",
                                password_hash=generate_password_hash("Citizen@12345")))
            db.session.commit()
        citizen = User.query.filter_by(email="demo@portal.local").first()
        texts = {"Garbage": "Garbage has not been collected for several days near the main road.",
                 "Water": "No water supply since morning; the pipeline seems to be leaking.",
                 "Road": "Large pothole causing traffic and risk to two-wheelers.",
                 "Electricity": "Street light has been out for a week; the lane is unsafe at night.",
                 "Drainage": "Open drain overflowing onto the street after rain."}
        for _ in range(80):
            cat = rng.choice(CATEGORIES)
            dept = Department.query.filter_by(name=cat).first()
            area, sev = rng.choice(AREAS), rng.choice(SEVERITIES)
            weather = rng.choice(["Normal", "Normal", "Rainy"])
            age_h = rng.uniform(2, 24 * 20)
            c = Complaint(tracking_id=new_tracking_id(), user_id=citizen.id if rng.random() < .5 else None,
                          category=cat, description=texts[cat], location=f"Ward {rng.randint(1, 40)}",
                          area_type=area, severity=sev, weather=weather, department=dept,
                          distance_km=round(rng.uniform(0.5, 15), 1),
                          submitted_at=utcnow() - timedelta(hours=age_h))
            db.session.add(c)
            run_prediction(c, rng.uniform(1, 18))
            add_history(c, "Submitted", "Complaint received.", "System")
            roll = rng.random()
            if roll < .55 and age_h > 24:
                c.assigned_at = c.submitted_at + timedelta(hours=rng.uniform(1, 12))
                c.status, c.resolved_at = "Resolved", c.assigned_at + timedelta(hours=rng.uniform(8, 120))
                add_history(c, "Resolved", "Issue fixed by field staff.", "Demo Officer (officer)")
                if rng.random() < .6:
                    db.session.add(Feedback(complaint=c, rating=rng.choice([3, 4, 4, 5, 5, 2]),
                                            comments="Thanks for the update."))
            elif roll < .8:
                c.assigned_at = c.submitted_at + timedelta(hours=rng.uniform(1, 12))
                c.status = rng.choice(["Assigned", "In Progress"])
                add_history(c, c.status, f"Assigned to {cat} department.", "Demo Officer (officer)")
        db.session.commit()
        print("Seeded 80 demo complaints. Demo citizen: demo@portal.local / Citizen@12345")

    return app


if __name__ == "__main__":
    create_app().run(debug=os.environ.get("FLASK_DEBUG") == "1", port=int(os.environ.get("PORT", 5000)))
