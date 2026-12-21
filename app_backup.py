
import os
import sqlite3
import uuid

from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify, send_from_directory
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

BASE = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

app.secret_key = os.environ.get(
    "CROPCARE_SECRET",
    "cropcare-development-key-change-before-deployment"
)

app.config["UPLOAD_FOLDER"] = os.path.join(BASE, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ALLOWED = {"png", "jpg", "jpeg", "webp"}

DB = os.path.join(BASE, "cropcare.db")

MODEL_PATH = os.path.join(
    BASE, "models", "crop_disease_model.keras"
)

_model = None
_class_names = None


# ==========================================
# 2. DISEASE ADVISORY INFORMATION
# ==========================================

ADVICE = {
    "healthy": (
        "Healthy leaf",
        "Continue regular monitoring, balanced watering and field sanitation."
    ),

    "early blight": (
        "Early blight",
        "Remove affected leaves, avoid overhead irrigation, rotate crops "
        "and seek locally approved fungicide guidance."
    ),

    "late blight": (
        "Late blight",
        "Isolate heavily affected plants, avoid wet foliage and contact "
        "a local agricultural officer promptly."
    ),

    "bacterial": (
        "Possible bacterial disease",
        "Avoid handling wet plants, sanitize tools, remove severely "
        "affected material and seek local diagnosis."
    )
}


# ==========================================
# 3. DATABASE CONNECTION
# ==========================================

def db():

    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row

    return con


# ==========================================
# 4. DATABASE INITIALIZATION AND MIGRATION
# ==========================================

def init_db():

    with db() as con:

        # Create users table if it does not exist
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'farmer',
                is_active INTEGER NOT NULL DEFAULT 1
            )
        """)

        # Check existing users table columns
        columns = {
            row["name"]
            for row in con.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        }

        # Add role column to existing database
        if "role" not in columns:

            con.execute("""
                ALTER TABLE users
                ADD COLUMN role TEXT NOT NULL DEFAULT 'farmer'
            """)

        # Add account status column
        if "is_active" not in columns:

            con.execute("""
                ALTER TABLE users
                ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1
            """)

        # Create detection history table
        con.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)


# ==========================================
# 5. FARMER LOGIN PROTECTION
# ==========================================

def login_required(fn):

    @wraps(fn)
    def wrapped(*args, **kwargs):

        if "user_id" not in session:

            return redirect(url_for("login"))

        if session.get("role") != "farmer":

            if session.get("role") == "admin":
                return redirect(url_for("admin_dashboard"))

            session.clear()
            return redirect(url_for("login"))

        return fn(*args, **kwargs)

    return wrapped


# ==========================================
# 6. ADMIN LOGIN PROTECTION
# ==========================================

def admin_required(fn):

    @wraps(fn)
    def wrapped(*args, **kwargs):

        if "user_id" not in session:

            return redirect(url_for("admin_login"))

        if session.get("role") != "admin":

            flash(
                "Administrator access required.",
                "error"
            )

            return redirect(url_for("dashboard"))

        return fn(*args, **kwargs)

    return wrapped


# ==========================================
# 7. LOAD AI MODEL
# ==========================================

def load_ai():

    global _model, _class_names

    if _model is None:

        try:

            import tensorflow as tf

            _model = tf.keras.models.load_model(
                MODEL_PATH
            )

            class_file = os.path.join(
                BASE, "models", "class_names.txt"
            )

            with open(
                class_file,
                encoding="utf-8"
            ) as f:

                _class_names = [
                    line.strip()
                    for line in f
                    if line.strip()
                ]

            if len(_class_names) != _model.output_shape[-1]:

                raise ValueError(
                    "Model output classes do not match class_names.txt"
                )

        except Exception as e:

            print("AI MODEL ERROR:", e)

            _model = None
            _class_names = None

            return None

    return _model


# ==========================================
# 8. CROP DISEASE PREDICTION
# ==========================================

def predict_image(path):

    model = load_ai()

    if model is None:

        raise RuntimeError(
            "The trained AI model is not installed or could not be loaded. "
            "Check models/crop_disease_model.keras and class_names.txt."
        )

    img = Image.open(path).convert("RGB")

    img = img.resize((224, 224))

    arr = np.asarray(
        img,
        dtype=np.float32
    )

    probs = model.predict(
        np.expand_dims(arr, 0),
        verbose=0
    )[0]

    idx = int(np.argmax(probs))

    return (
        _class_names[idx],
        float(probs[idx]) * 100
    )


# ==========================================
# 9. HOME PAGE
# ==========================================

@app.route("/")
def home():

    if "user_id" in session:

        if session.get("role") == "admin":

            return redirect(
                url_for("admin_dashboard")
            )

        return redirect(
            url_for("dashboard")
        )

    return render_template("index.html")


# ==========================================
# 10. FARMER REGISTRATION
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if not name or not email or len(password) < 8:

            flash(
                "Enter all details. Password must contain at least 8 characters.",
                "error"
            )

        else:

            try:

                with db() as con:

                    cur = con.execute("""
                        INSERT INTO users
                        (name, email, password, created_at)
                        VALUES (?, ?, ?, ?)
                    """, (
                        name,
                        email,
                        generate_password_hash(password),
                        datetime.now().isoformat(timespec="seconds")
                    ))

                    user_id = cur.lastrowid

                session.clear()

                session["user_id"] = user_id
                session["name"] = name
                session["role"] = "farmer"

                return redirect(
                    url_for("dashboard")
                )

            except sqlite3.IntegrityError:

                flash(
                    "An account with this email already exists.",
                    "error"
                )

    return render_template(
        "auth.html",
        mode="register"
    )


# ==========================================
# 11. FARMER LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).lower().strip()

        password = request.form.get(
            "password", ""
        )

        with db() as con:

            user = con.execute("""
                SELECT * FROM users
                WHERE email = ?
            """, (email,)).fetchone()

        if user and check_password_hash(
            user["password"], password
        ):

            if not user["is_active"]:

                flash(
                    "Your account is inactive. Contact administrator.",
                    "error"
                )

                return render_template(
                    "auth.html",
                    mode="login"
                )

            if user["role"] != "farmer":

                flash(
                    "Please use administrator login.",
                    "error"
                )

                return render_template(
                    "auth.html",
                    mode="login"
                )

            session.clear()

            session["user_id"] = user["id"]
            session["name"] = user["name"]
            session["role"] = "farmer"

            return redirect(
                url_for("dashboard")
            )

        flash(
            "Incorrect email or password.",
            "error"
        )

    return render_template(
        "auth.html",
        mode="login"
    )


# ==========================================
# 12. FARMER LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("home")
    )


# ==========================================
# 13. FARMER DASHBOARD
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    with db() as con:

        scans = con.execute("""
            SELECT * FROM scans
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 5
        """, (
            session["user_id"],
        )).fetchall()

        total = con.execute("""
            SELECT COUNT(*)
            FROM scans
            WHERE user_id = ?
        """, (
            session["user_id"],
        )).fetchone()[0]

        healthy = con.execute("""
            SELECT COUNT(*)
            FROM scans
            WHERE user_id = ?
            AND lower(prediction) LIKE '%healthy%'
        """, (
            session["user_id"],
        )).fetchone()[0]

    return render_template(
        "dashboard.html",
        scans=scans,
        total=total,
        healthy=healthy
    )


# ==========================================
# 14. CROP DISEASE DETECTION
# ==========================================

@app.route("/detect", methods=["GET", "POST"])
@login_required
def detect():

    result = None

    if request.method == "POST":

        file = request.files.get("leaf_image")

        if not file or not file.filename:

            flash(
                "Please select a leaf image.",
                "error"
            )

        elif (
            "." not in file.filename
            or file.filename.rsplit(".", 1)[1].lower() not in ALLOWED
        ):

            flash(
                "Upload a JPG, JPEG, PNG or WEBP image.",
                "error"
            )

        else:

            original_name = secure_filename(
                file.filename
            )

            filename = (
                str(uuid.uuid4()) + "_" + original_name
            )

            path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            file.save(path)

            try:

                with Image.open(path) as im:

                    im.verify()

                prediction, confidence = predict_image(
                    path
                )

                with db() as con:

                    con.execute("""
                        INSERT INTO scans
                        (user_id, filename, prediction,
                         confidence, created_at)
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        session["user_id"],
                        filename,
                        prediction,
                        confidence,
                        datetime.now().isoformat(timespec="seconds")
                    ))

                low = prediction.lower()

                advice = next(
                    (
                        value[1]
                        for key, value in ADVICE.items()
                        if key in low
                    ),
                    "Compare symptoms with a trusted local agricultural "
                    "source and consult an agricultural expert before treatment."
                )

                result = {
                    "prediction": prediction.replace(
                        "___", " – "
                    ).replace("_", " "),

                    "confidence": round(
                        confidence, 1
                    ),

                    "advice": advice,

                    "filename": filename
                }

            except RuntimeError as e:

                if os.path.exists(path):
                    os.remove(path)

                flash(str(e), "error")

            except Exception as e:

                print("IMAGE DETECTION ERROR:", e)

                if os.path.exists(path):
                    os.remove(path)

                flash(
                    "Could not process this image. "
                    "Please upload a clear crop-leaf photo.",
                    "error"
                )

    return render_template(
        "detect.html",
        result=result
    )


# ==========================================
# 15. FARMER DETECTION HISTORY
# ==========================================

@app.route("/history")
@login_required
def history():

    with db() as con:

        scans = con.execute("""
            SELECT * FROM scans
            WHERE user_id = ?
            ORDER BY id DESC
        """, (
            session["user_id"],
        )).fetchall()

    return render_template(
        "history.html",
        scans=scans
    )


# ==========================================
# 16. ADMIN LOGIN
# ==========================================

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():

    if session.get("role") == "admin":

        return redirect(
            url_for("admin_dashboard")
        )

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).lower().strip()

        password = request.form.get(
            "password", ""
        )

        with db() as con:

            admin = con.execute("""
                SELECT * FROM users
                WHERE email = ?
                AND role = 'admin'
                AND is_active = 1
            """, (
                email,
            )).fetchone()

        if admin and check_password_hash(
            admin["password"], password
        ):

            session.clear()

            session["user_id"] = admin["id"]
            session["name"] = admin["name"]
            session["role"] = "admin"

            return redirect(
                url_for("admin_dashboard")
            )

        flash(
            "Invalid administrator email or password.",
            "error"
        )

    return render_template(
        "admin_login.html"
    )


# ==========================================
# 17. ADMIN DASHBOARD
# ==========================================

@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():

    with db() as con:

        total_farmers = con.execute("""
            SELECT COUNT(*)
            FROM users
            WHERE role = 'farmer'
        """).fetchone()[0]

        active_farmers = con.execute("""
            SELECT COUNT(*)
            FROM users
            WHERE role = 'farmer'
            AND is_active = 1
        """).fetchone()[0]

        total_scans = con.execute("""
            SELECT COUNT(*)
            FROM scans
        """).fetchone()[0]

        total_healthy = con.execute("""
            SELECT COUNT(*)
            FROM scans
            WHERE lower(prediction) LIKE '%healthy%'
        """).fetchone()[0]

        total_diseased = (
            total_scans - total_healthy
        )

        recent_scans = con.execute("""
            SELECT
                scans.*,
                users.name AS farmer_name
            FROM scans
            JOIN users
            ON scans.user_id = users.id
            ORDER BY scans.id DESC
            LIMIT 10
        """).fetchall()

    return render_template(
        "admin_dashboard.html",
        total_farmers=total_farmers,
        active_farmers=active_farmers,
        total_scans=total_scans,
        total_healthy=total_healthy,
        total_diseased=total_diseased,
        recent_scans=recent_scans
    )


# ==========================================
# 18. ADMIN FARMER MANAGEMENT
# ==========================================

@app.route("/admin/farmers")
@admin_required
def admin_farmers():

    with db() as con:

        farmers = con.execute("""
            SELECT
                id,
                name,
                email,
                created_at,
                is_active
            FROM users
            WHERE role = 'farmer'
            ORDER BY id DESC
        """).fetchall()

    return render_template(
        "admin_farmers.html",
        farmers=farmers
    )


# ==========================================
# 19. ACTIVATE / DEACTIVATE FARMER
# ==========================================

@app.route(
    "/admin/farmer/<int:farmer_id>/toggle",
    methods=["POST"]
)
@admin_required
def toggle_farmer(farmer_id):

    with db() as con:

        farmer = con.execute("""
            SELECT id, is_active
            FROM users
            WHERE id = ?
            AND role = 'farmer'
        """, (
            farmer_id,
        )).fetchone()

        if farmer:

            new_status = (
                0 if farmer["is_active"] else 1
            )

            con.execute("""
                UPDATE users
                SET is_active = ?
                WHERE id = ?
                AND role = 'farmer'
            """, (
                new_status,
                farmer_id
            ))

            flash(
                "Farmer account status updated.",
                "success"
            )

        else:

            flash(
                "Farmer account not found.",
                "error"
            )

    return redirect(
        url_for("admin_farmers")
    )


# ==========================================
# 20. ADMIN LOGOUT
# ==========================================


# ==========================================
# 20. ADMIN LOGOUT
# ==========================================


# ==========================================
# 20. ADMIN LOGOUT
# ==========================================

@app.route("/admin/logout")
@admin_required
def admin_logout():

    # Clear admin login session
    session.clear()

    # Show logout confirmation
    flash("Admin logged out successfully.", "success")

    # Redirect to the main home page (index.html)
    return redirect(url_for("home"))



# ==========================================
# 21. MODEL AND DATASET STATUS API
# ==========================================

@app.route("/api/status")
def status():

    return jsonify({
        "model_ready": os.path.exists(MODEL_PATH),
        "dataset": "PlantVillage (Kaggle)"
    })


# ==========================================
# 22. SECURE UPLOADED IMAGE ACCESS
# ==========================================

@app.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):

    # Only allow farmers to view their own images
    with db() as con:

        scan = con.execute("""
            SELECT id FROM scans
            WHERE filename = ?
            AND user_id = ?
        """, (
            filename,
            session["user_id"]
        )).fetchone()

    if not scan:

        return "Image not found or access denied.", 404

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ==========================================
# 23. FILE SIZE ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "Image is too large. Maximum upload size is 8 MB.",
        "error"
    )

    return redirect(
        url_for("detect")
    )


# ==========================================
# 24. RUN CROPCARE AI WEBSITE
# ==========================================

if __name__ == "__main__":

    init_db()

    print("\n================================")
    print("       CROPCARE AI WEBSITE")
    print("================================")
    print("Farmer Login: http://127.0.0.1:5000/login")
    print("Admin Login:  http://127.0.0.1:5000/admin/login")
    print("================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
