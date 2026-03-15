import sqlite3
import bcrypt

DB_FILE = "app.db"

ROLE_LIMITS = {"unauthorized": 0, "base": 500, "pro": 10000, "enterprise": 1000000}


def hash_password(password: str) -> str:
    """Хеширует пароль с помощью bcrypt."""
    pwd_bytes = password.encode("utf-8")
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(pwd_bytes, salt)
    return hashed.decode("utf-8")


def init_db():
    """Создает SQLite базу данных и заполняет тестовыми пользователями."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            hashed_password TEXT NOT NULL,
            role TEXT NOT NULL,
            tokens_used INTEGER DEFAULT 0
        )
    """)

    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        demo_users = [
            ("guest", hash_password("guest_pass"), "unauthorized", 0),
            ("user_base", hash_password("base_pass"), "base", 0),
            ("user_pro", hash_password("pro_pass"), "pro", 0),
            ("admin", hash_password("admin_pass"), "enterprise", 0),
        ]
        cursor.executemany("INSERT INTO users VALUES (?, ?, ?, ?)", demo_users)

    conn.commit()
    conn.close()


def get_user_db(username: str) -> dict | None:
    """Получает пользователя из БД по username."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()

    if row:
        return dict(row)
    return None


def add_tokens_used(username: str, tokens: int):
    """Прибавляет потраченные токены пользователю."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE users SET tokens_used = tokens_used + ? WHERE username = ?",
        (tokens, username),
    )
    conn.commit()
    conn.close()


def create_user(username: str, hashed_password: str, role: str = "base"):
    """Создает нового пользователя в БД."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, hashed_password, role, tokens_used) VALUES (?, ?, ?, ?)",
            (username, hashed_password, role, 0),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()
