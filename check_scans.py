
import sqlite3

conn = sqlite3.connect("cropcare.db")
cursor = conn.cursor()

print("\n===== SCANS BY USER =====")
cursor.execute("SELECT user_id, COUNT(*) FROM scans GROUP BY user_id")
print(cursor.fetchall())

print("\n===== ALL FARMERS =====")
cursor.execute(
    "SELECT id, name, email FROM users WHERE role = ?",
    ("farmer",)
)
print(cursor.fetchall())

print("\n===== TOTAL SCANS =====")
cursor.execute("SELECT COUNT(*) FROM scans")
print(cursor.fetchone()[0])

conn.close()
