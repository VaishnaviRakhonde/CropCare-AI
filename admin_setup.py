
import sqlite3
from getpass import getpass

from werkzeug.security import generate_password_hash
from app import init_db, db


def create_admin():

    print("\n====================================")
    print("       CROPCARE AI ADMIN SETUP")
    print("====================================\n")

    # Initialize existing database
    init_db()

    # Get administrator information
    name = input("Enter Admin Name: ").strip()
    email = input("Enter Admin Email: ").strip().lower()

    # Visible password entry for VS Code terminal compatibility
    password = input("Enter Admin Password: ")
    confirm_password = input("Confirm Admin Password: ")

    # Validate information
    if not name or not email:
        print("\nERROR: Name and email are required.")
        return

    if "@" not in email or "." not in email.split("@")[-1]:
        print("\nERROR: Enter a valid email address.")
        return

    if len(password) < 12:
        print("\nERROR: Password must contain at least 12 characters.")
        return

    if password != confirm_password:
        print("\nERROR: Passwords do not match.")
        return

    try:

        with db() as con:

            # Check existing email
            existing = con.execute(
                "SELECT id FROM users WHERE email = ?",
                (email,)
            ).fetchone()

            if existing:
                print("\nERROR: This email already exists.")
                return

            # Hash password
            hashed_password = generate_password_hash(password)

            # Create administrator
            con.execute("""
                INSERT INTO users
                (
                    name,
                    email,
                    password,
                    created_at,
                    role,
                    is_active
                )
                VALUES (?, ?, ?, datetime('now'), 'admin', 1)
            """, (
                name,
                email,
                hashed_password
            ))

        print("\n====================================")
        print(" ADMIN ACCOUNT CREATED SUCCESSFULLY")
        print("====================================")
        print("Name:", name)
        print("Email:", email)
        print("Role: Admin")
        print("Status: Active")
        print("\nAdmin Login:")
        print("http://127.0.0.1:5000/admin/login")
        print("====================================")

    except sqlite3.Error as error:

        print("\nDATABASE ERROR:", error)


if __name__ == "__main__":
    create_admin()
