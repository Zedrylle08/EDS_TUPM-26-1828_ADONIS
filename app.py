from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from flask_wtf.csrf import CSRFError, CSRFProtect
from sqlalchemy.exc import IntegrityError
from werkzeug.security import check_password_hash, generate_password_hash

from analysis.pipeline import PipelineError, OUTPUT_ROOT, run_pipeline
from forms import LoginForm, LogoutForm, RegistrationForm, RunAnalysisForm
from models import User, db


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

login_manager = LoginManager()
csrf = CSRFProtect()


def _is_safe_next_url(target: str | None) -> bool:
    if not target:
        return False
    ref = urlsplit(request.host_url)
    test = urlsplit(urljoin(request.host_url, target))
    return test.scheme in {"http", "https"} and ref.netloc == test.netloc


def _read_summary(output_root: Path) -> dict[str, object] | None:
    path = output_root / "tables" / "analysis_summary.json"
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        current_app.logger.warning("Could not read saved analysis summary: %s", exc)
        return None


def _read_preview(output_root: Path) -> list[dict[str, str]]:
    path = output_root / "tables" / "cleaned_preview.csv"
    try:
        import csv

        with path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))
    except FileNotFoundError:
        return []
    except OSError as exc:
        current_app.logger.warning("Could not read the cleaned-data preview: %s", exc)
        return []


def create_app(test_config: dict[str, object] | None = None) -> Flask:
    app = Flask(__name__, instance_relative_config=True)
    secret_key = os.environ.get("FLASK_SECRET_KEY")
    app.config.from_mapping(
        SECRET_KEY=secret_key,
        SQLALCHEMY_DATABASE_URI=f"sqlite:///{Path(app.instance_path) / 'app.sqlite'}",
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        OUTPUT_ROOT=str(OUTPUT_ROOT),
        WTF_CSRF_TIME_LIMIT=3600,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)
    if not app.config.get("SECRET_KEY"):
        raise RuntimeError(
            "FLASK_SECRET_KEY is not configured. Copy .env.example to .env and set "
            "a unique random secret before starting the application."
        )

    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    login_manager.login_view = "login"
    login_manager.login_message = "Sign in to access the research dashboard."
    login_manager.login_message_category = "info"

    @login_manager.user_loader
    def load_user(user_id: str) -> User | None:
        try:
            return db.session.get(User, int(user_id))
        except ValueError:
            return None

    @app.get("/")
    def home():
        return render_template("home.html", logout_form=LogoutForm())

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        form = RegistrationForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            if User.query.filter_by(email=email).first():
                flash("An account with that email already exists.", "error")
            else:
                user = User(
                    email=email,
                    password_hash=generate_password_hash(form.password.data),
                )
                db.session.add(user)
                try:
                    db.session.commit()
                except IntegrityError:
                    db.session.rollback()
                    flash("An account with that email already exists.", "error")
                else:
                    flash("Account created. You can now sign in.", "success")
                    return redirect(url_for("login"))
        return render_template("register.html", form=form, logout_form=LogoutForm())

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        form = LoginForm()
        if form.validate_on_submit():
            user = User.query.filter_by(email=form.email.data.strip().lower()).first()
            if user and check_password_hash(user.password_hash, form.password.data):
                login_user(user)
                flash("Welcome back. Your research dashboard is ready.", "success")
                next_url = request.args.get("next")
                return redirect(
                    next_url if _is_safe_next_url(next_url) else url_for("dashboard")
                )
            flash("Email or password was not recognized.", "error")
        return render_template("login.html", form=form, logout_form=LogoutForm())

    @app.post("/logout")
    @login_required
    def logout():
        form = LogoutForm()
        if not form.validate_on_submit():
            flash("Sign-out request expired. Please try again.", "error")
            return redirect(url_for("dashboard"))
        logout_user()
        return redirect(url_for("signed_out"))

    @app.get("/signed-out")
    def signed_out():
        return render_template("signed_out.html", logout_form=LogoutForm())

    @app.route("/dashboard", methods=["GET", "POST"])
    @login_required
    def dashboard():
        form = RunAnalysisForm()
        output_root = Path(app.config["OUTPUT_ROOT"])
        if request.method == "POST":
            if not form.validate_on_submit():
                flash("The analysis request expired. Refresh the page and try again.", "error")
            else:
                try:
                    results = run_pipeline(
                        dataset_path=app.config.get("DATASET_PATH"),
                        output_dir=output_root,
                    )
                except (PipelineError, OSError) as exc:
                    app.logger.warning("Research pipeline did not complete: %s", exc)
                    flash(f"Analysis could not be completed: {exc}", "error")
                else:
                    flash(
                        f"Analysis refreshed using {results['observations']} cleaned records.",
                        "success",
                    )
                    return redirect(url_for("dashboard"))
        results = _read_summary(output_root)
        logout_form = LogoutForm()
        return render_template(
            "dashboard.html",
            form=form,
            logout_form=logout_form,
            results=results,
            preview=_read_preview(output_root),
        )

    @app.get("/methodology")
    def methodology():
        return render_template("methodology.html", logout_form=LogoutForm())

    @app.get("/research-output/<category>/<path:filename>")
    @login_required
    def research_output(category: str, filename: str):
        directories = {
            "static": "static",
            "animations": "animations",
            "tables": "tables",
        }
        if category not in directories or Path(filename).name != filename:
            abort(404)
        output_directory = Path(app.config["OUTPUT_ROOT"]) / directories[category]
        if not (output_directory / filename).is_file():
            abort(404)
        return send_from_directory(output_directory, filename, as_attachment=False)

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("404.html", logout_form=LogoutForm()), 404

    @app.errorhandler(CSRFError)
    def csrf_error(_error):
        app.logger.info("Rejected a request with an invalid or expired CSRF token.")
        return render_template("csrf_error.html", logout_form=LogoutForm()), 400

    with app.app_context():
        db.create_all()

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
