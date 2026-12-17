import hashlib
import hmac
import os
import sqlite3

from config import DATA_DIR


class Database:
    def __init__(self, path=DATA_DIR / "database.db"):
        DATA_DIR.mkdir(exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row  # lets us use row["column"]
        self.create_tables()

    def create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT UNIQUE,
                salt BLOB,
                password_hash BLOB
            )""")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS grasps (
                id INTEGER PRIMARY KEY,
                user_id INTEGER,
                gripper TEXT,
                object TEXT,
                x REAL, y REAL, z REAL, roll REAL, pitch REAL, yaw REAL,
                success INTEGER,
                shake_score REAL
            )""")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY,
                user_id INTEGER,
                path TEXT,
                accuracy REAL,
                gripper TEXT,
                object TEXT,
                classifier TEXT
            )""")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS activity (
                id INTEGER PRIMARY KEY,
                user_id INTEGER,
                action TEXT,
                time TEXT DEFAULT CURRENT_TIMESTAMP
            )""")
        self.conn.commit()

    def hash_password(self, password, salt):
        return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100000)

    def add_user(self, username, password):
        if not username or not password:
            return False
        salt = os.urandom(16)
        password_hash = self.hash_password(password, salt)
        try:
            self.conn.execute(
                "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
                (username, salt, password_hash))
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:  # username already taken
            return False

    def verify_user(self, username, password):
        row = self.conn.execute(
            "SELECT id, salt, password_hash FROM users WHERE username = ?",
            (username,)).fetchone()
        if row is None:
            return None
        attempt = self.hash_password(password, row["salt"])
        if hmac.compare_digest(attempt, row["password_hash"]):
            return row["id"]
        return None

    def save_grasp(self, user_id, gripper, obj, pose, success, shake_score=None):
        x, y, z, roll, pitch, yaw = pose
        self.conn.execute(
            "INSERT INTO grasps (user_id, gripper, object, x, y, z, roll, pitch, yaw, success, shake_score) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, gripper, obj, x, y, z, roll, pitch, yaw, success, shake_score))
        self.conn.commit()

    def get_grasps(self, user_id):
        rows = self.conn.execute(
            "SELECT * FROM grasps WHERE user_id = ?", (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def save_model(self, user_id, path, accuracy, gripper, obj, classifier):
        self.conn.execute(
            "INSERT INTO models (user_id, path, accuracy, gripper, object, classifier) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, str(path), accuracy, gripper, obj, classifier))
        self.conn.commit()

    def get_models(self, user_id):
        rows = self.conn.execute(
            "SELECT * FROM models WHERE user_id = ?", (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def delete_grasp(self, user_id, grasp_id):
        cursor = self.conn.execute(
            "DELETE FROM grasps WHERE id = ? AND user_id = ?", (grasp_id, user_id))
        self.conn.commit()
        return cursor.rowcount == 1   # False if it doesn't exist or isn't this user's

    def delete_model(self, user_id, model_id):
        row = self.conn.execute(
            "SELECT path FROM models WHERE id = ? AND user_id = ?",
            (model_id, user_id)).fetchone()
        if row is None:
            return None
        self.conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
        self.conn.commit()
        return row["path"]   # so the controller can delete the model file

    def get_grasp_stats(self, user_id):
        rows = self.conn.execute(
            "SELECT gripper, object, COUNT(*) AS grasps, AVG(success) AS success_rate "
            "FROM grasps WHERE user_id = ? GROUP BY gripper, object", (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def log_activity(self, user_id, action):
        self.conn.execute(
            "INSERT INTO activity (user_id, action) VALUES (?, ?)", (user_id, action))
        self.conn.commit()

    def get_activity(self, user_id):
        rows = self.conn.execute(
            "SELECT action, time FROM activity WHERE user_id = ?", (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def close(self):
        self.conn.close()
