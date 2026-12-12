# Citizen Feedback Portal for Municipal Services

A web portal where residents file complaints (logged in or anonymously), track them, and rate the outcome.
Officers triage and resolve them; admins manage users and the system. A Random Forest model predicts whether
each complaint will be resolved within 3 days and flags likely-late ones as **High priority**.

**Stack:** Python · Flask · SQLAlchemy (SQLite by default, MySQL supported) · HTML/CSS (Jinja) · scikit-learn · reCAPTCHA

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                          # http://127.0.0.1:5000
```

First run creates the database, five departments, and two staff accounts:

| Role    | Email                 | Password        | Log in at      |
|---------|-----------------------|-----------------|----------------|
| Admin   | admin@portal.local    | Admin@12345     | /staff/login   |
| Officer | officer@portal.local  | Officer@12345   | /staff/login   |

Change these (set `ADMIN_EMAIL` / `ADMIN_PASSWORD` before the first run, or add real staff in **Admin → Users**).

For a populated demo (80 complaints, ratings, a citizen account `demo@portal.local` / `Citizen@12345`):

```bash
flask --app app seed-demo
```

Run the tests: `python -m pytest -q`

## Configuration (environment variables, see `.env.example`)

- `SECRET_KEY`: set to a long random string outside local use.
- `DATABASE_URL`: e.g. `mysql+pymysql://user:pass@localhost:3306/citizen_portal` (create the empty database first; tables are created automatically).
- `RECAPTCHA_SITE_KEY` / `RECAPTCHA_SECRET_KEY`: Google reCAPTCHA v2 keys. Without them, a built-in math captcha is used so the app works offline.

## Features by role

- **Citizen / anonymous:** register, log in, file complaints with optional photo/PDF, get a tracking number (anonymous filers must save it), track status, notifications and history (registered users), rate outcomes.
- **Officer:** staff login with captcha, filter/search all complaints, assign to a department, update status with a note, view the delay prediction, reports, CSV export.
- **Admin:** everything officers do, plus create/deactivate staff accounts, set department staff counts and current weather (model inputs), view model metrics and feature importance, retrain.
- **System:** automatic acknowledgement and status notifications, complaint-ID generation, data storage and retrieval.

## How the ML layer works

`ml/train_model.py` is the notebook as a script: the same 5,000-row synthetic dataset, delay rule and three models
(Logistic Regression, Decision Tree, Random Forest). Random Forest is saved to `ml/model.joblib`
(auto-trained on first use if missing). Run `python -m ml.train_model` to retrain.

At runtime (`ml/predictor.py` + `app.py`):

1. **On submission** the app builds the 8 model features: issue type, area type and severity (from the form), weather (admin setting),
   department load (open complaints in that department, floored at 5 to match the training range), staff available (department setting),
   distance (entered, or a default by area type) and expected hours-to-assign (department average).
2. The model returns P(resolved within 3 days). Below 50% means **High priority**, otherwise Normal.
3. **On assignment** the prediction is recomputed using the real elapsed hours to assignment, and the history records the re-evaluation.

## Project layout

```
app.py              routes, auth, CSRF, captcha, role checks, CLI commands (seed-demo, train-model)
models.py           User, Department, Complaint, StatusHistory, Notification, Feedback, Setting
ml/                 train_model.py, predictor.py (+ model.joblib, metrics.json)
templates/ static/  Jinja pages and CSS
tests/              pytest suite (flows, roles, validation, CSRF, model sanity)
```

## Security notes

Passwords are hashed (Werkzeug), all queries go through the ORM (no string-built SQL), forms are CSRF-protected,
uploads are type- and size-restricted and only served to the owner or staff, repeated failed logins are throttled,
and staff login requires a captcha. For production, serve behind HTTPS, set a real `SECRET_KEY`, and use gunicorn.


