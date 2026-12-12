import pytest

from app import create_app
from ml import predictor
from models import Complaint, Notification, User, db


@pytest.fixture()
def app(tmp_path):
    app = create_app({"TESTING": True, "CAPTCHA_DISABLED": True, "CSRF_DISABLED": True,
                      "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path/'t.db'}",
                      "UPLOAD_FOLDER": str(tmp_path)})
    yield app


@pytest.fixture()
def client(app):
    return app.test_client()


COMPLAINT = {"category": "Water", "area_type": "Rural", "severity": "Low",
             "description": "No water supply for three days in our lane.", "location": "Ward 5"}


def file_anonymous(client, **over):
    return client.post("/complaint/new", data={"mode": "anon", **COMPLAINT, **over})


def test_pages_render(client):
    for url in ["/", "/login", "/register", "/staff/login", "/track", "/feedback", "/complaint/new",
                "/complaint/new?mode=anon"]:
        assert client.get(url).status_code == 200, url


def test_anonymous_complaint_and_tracking(client, app):
    r = file_anonymous(client)
    assert r.status_code == 200 and b"CMP-" in r.data
    with app.app_context():
        c = Complaint.query.one()
        assert c.user_id is None and c.on_time_prob is not None and c.department.name == "Water"
        tid = c.tracking_id
    page = client.get(f"/track?id={tid}")
    assert b"Submitted" in page.data
    assert b"No water supply" not in page.data          # anonymous viewers only get basic status
    assert b"No complaint found" in client.get("/track?id=CMP-NOPE0000").data


def test_validation_rejects_bad_input(client, app):
    r = file_anonymous(client, description="short")
    assert b"at least 10 characters" in r.data
    r = file_anonymous(client, category="Parks")
    assert b"valid category" in r.data
    with app.app_context():
        assert Complaint.query.count() == 0


def test_citizen_flow_with_notifications(client, app):
    client.post("/register", data={"name": "Asha", "email": "asha@example.com",
                                   "password": "supersecret1", "confirm": "supersecret1"})
    assert client.post("/login", data={"email": "asha@example.com", "password": "wrong"}).status_code == 200
    r = client.post("/login", data={"email": "asha@example.com", "password": "supersecret1"})
    assert r.status_code == 302
    r = client.post("/complaint/new", data={"mode": "user", **COMPLAINT})
    assert b"CMP-" in r.data
    with app.app_context():
        c = Complaint.query.one()
        assert c.user_id is not None
        assert Notification.query.filter_by(user_id=c.user_id).count() == 1
    assert b"Asha" in client.get("/dashboard").data


def test_staff_requires_login_and_role(client, app):
    assert client.get("/officer").status_code == 302
    client.post("/register", data={"name": "Asha", "email": "a@example.com",
                                   "password": "supersecret1", "confirm": "supersecret1"})
    client.post("/login", data={"email": "a@example.com", "password": "supersecret1"})
    assert client.get("/officer").status_code == 403          # citizens can't enter staff pages
    assert client.get("/admin/users").status_code == 403


def test_officer_assign_and_resolve(client, app):
    file_anonymous(client)
    assert client.post("/staff/login", data={"email": "officer@portal.local", "password": "Officer@12345"}).status_code == 302
    with app.app_context():
        c = Complaint.query.one()
        cid, dept_id = c.id, c.department_id
    client.post(f"/officer/c/{cid}", data={"action": "assign", "department_id": dept_id})
    client.post(f"/officer/c/{cid}", data={"action": "status", "status": "Resolved", "note": "Pipe repaired"})
    with app.app_context():
        c = db.session.get(Complaint, cid)
        assert c.status == "Resolved" and c.resolved_at and c.assigned_at
        assert [h.status for h in c.history] == ["Submitted", "Assigned", "Resolved"]
    assert client.get("/officer/reports").status_code == 200
    assert b"tracking_id" in client.get("/officer/export.csv").data
    assert client.get("/admin/users").status_code == 403       # officer is not an admin


def test_admin_pages(client):
    client.post("/staff/login", data={"email": "admin@portal.local", "password": "Admin@12345"})
    for url in ["/admin/users", "/admin/system", "/officer"]:
        assert client.get(url).status_code == 200, url


def test_csrf_is_enforced(tmp_path):
    app = create_app({"TESTING": True, "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path/'c.db'}",
                      "UPLOAD_FOLDER": str(tmp_path)})
    assert app.test_client().post("/login", data={"email": "x", "password": "y"}).status_code == 400


def test_model_behaves_sensibly():
    """Slow-looking scenario should score lower than a fast-looking one."""
    slow = predictor.predict_on_time("Road", "Rural", "Low", "Rainy", 45, 4, 12, 20)
    fast = predictor.predict_on_time("Road", "Urban", "High", "Normal", 8, 15, 2, 2)
    assert slow < 0.2 and fast > 0.9
    assert predictor.priority_for(slow) == "High" and predictor.priority_for(fast) == "Normal"
