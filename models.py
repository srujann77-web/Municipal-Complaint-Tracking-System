from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Department(db.Model):
    __tablename__ = "departments"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(50), unique=True, nullable=False)
    staff_available = db.Column(db.Integer, nullable=False, default=10)   # ML feature
    avg_assign_hr = db.Column(db.Float, nullable=False, default=6.0)      # ML feature (initial guess)


class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(10), nullable=False, default="citizen")  # citizen | officer | admin
    department_id = db.Column(db.Integer, db.ForeignKey("departments.id"))
    active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, default=utcnow)
    department = db.relationship("Department")

    @property
    def is_staff(self):
        return self.role in ("officer", "admin")


class Complaint(db.Model):
    __tablename__ = "complaints"
    id = db.Column(db.Integer, primary_key=True)
    tracking_id = db.Column(db.String(16), unique=True, nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))          # NULL => anonymous
    category = db.Column(db.String(30), nullable=False)
    description = db.Column(db.Text, nullable=False)
    location = db.Column(db.String(200))
    area_type = db.Column(db.String(15), nullable=False)
    severity = db.Column(db.String(10), nullable=False)
    distance_km = db.Column(db.Float, nullable=False)
    weather = db.Column(db.String(10), nullable=False, default="Normal")
    status = db.Column(db.String(15), nullable=False, default="Submitted", index=True)
    priority = db.Column(db.String(10), nullable=False, default="Normal")
    on_time_prob = db.Column(db.Float)                                   # ML: P(resolved within 3 days)
    department_id = db.Column(db.Integer, db.ForeignKey("departments.id"))
    attachment = db.Column(db.String(255))
    submitted_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    assigned_at = db.Column(db.DateTime)
    resolved_at = db.Column(db.DateTime)

    user = db.relationship("User")
    department = db.relationship("Department")
    history = db.relationship("StatusHistory", back_populates="complaint",
                              order_by="StatusHistory.changed_at", cascade="all, delete-orphan")

    @property
    def is_open(self):
        return self.status in ("Submitted", "Assigned", "In Progress")


class StatusHistory(db.Model):
    __tablename__ = "status_history"
    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.id"), nullable=False)
    status = db.Column(db.String(15), nullable=False)
    note = db.Column(db.String(500))
    changed_by = db.Column(db.String(100))
    changed_at = db.Column(db.DateTime, default=utcnow)
    complaint = db.relationship("Complaint", back_populates="history")


class Notification(db.Model):
    __tablename__ = "notifications"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.id"))
    message = db.Column(db.String(300), nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow)
    is_read = db.Column(db.Boolean, nullable=False, default=False)
    complaint = db.relationship("Complaint")


class Feedback(db.Model):
    __tablename__ = "feedback"
    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.id"))
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    rating = db.Column(db.Integer, nullable=False)
    comments = db.Column(db.String(1000))
    created_at = db.Column(db.DateTime, default=utcnow)
    complaint = db.relationship("Complaint")


class Setting(db.Model):
    __tablename__ = "settings"
    key = db.Column(db.String(50), primary_key=True)
    value = db.Column(db.String(200), nullable=False)
