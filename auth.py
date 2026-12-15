"""Simple login system for the Streamlit app.

* Passwords are never stored in plain text: PBKDF2-HMAC-SHA256 with a random salt per user.
* Users live in data/users.json (created on first run with two demo accounts).
* Roles: "admin" (can manage users) and "teacher".
"""
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime

import streamlit as st

USERS_FILE = "data/users.json"
ITERATIONS = 200_000
MAX_ATTEMPTS = 5

DEMO_ACCOUNTS = {"admin": ("Administrator", "Admin@123", "admin"),
                 "teacher": ("Demo Teacher", "Teacher@123", "teacher")}


# ------------------------------------------------------------------ storage + hashing
def _hash(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), ITERATIONS).hex()


def _record(name: str, password: str, role: str) -> dict:
    salt = secrets.token_hex(16)
    return {"name": name, "role": role, "salt": salt, "hash": _hash(password, salt),
            "created": datetime.now().strftime("%Y-%m-%d %H:%M")}


def save_users(users: dict) -> None:
    os.makedirs(os.path.dirname(USERS_FILE) or ".", exist_ok=True)
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def load_users() -> dict:
    if not os.path.exists(USERS_FILE):
        save_users({u: _record(n, p, r) for u, (n, p, r) in DEMO_ACCOUNTS.items()})
    with open(USERS_FILE, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ core logic (testable)
def verify_login(username: str, password: str):
    """Return {'username','name','role'} if credentials are correct, otherwise None."""
    users = load_users()
    key = (username or "").strip().lower()
    rec = users.get(key)
    salt = rec["salt"] if rec else "00" * 16          # same work for unknown users
    ok = hmac.compare_digest(_hash(password or "", salt), rec["hash"] if rec else "x")
    if rec and ok:
        return {"username": key, "name": rec["name"], "role": rec["role"]}
    return None


def register_user(username: str, name: str, password: str, confirm: str, role: str = "teacher"):
    """Create a new account. Returns (success: bool, message: str)."""
    username = (username or "").strip().lower()
    name = (name or "").strip()
    if not re.fullmatch(r"[a-z0-9_]{3,20}", username):
        return False, "Username must be 3-20 characters: letters, numbers or underscore."
    if not name:
        return False, "Please enter your full name."
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters."
    if password != confirm:
        return False, "Passwords do not match."
    users = load_users()
    if username in users:
        return False, "This username is already taken."
    users[username] = _record(name, password, role)
    save_users(users)
    return True, "Account created. You can log in now."


def delete_user(username: str):
    users = load_users()
    if username not in users or username == "admin":
        return False
    del users[username]
    save_users(users)
    return True


# ------------------------------------------------------------------ Streamlit UI
def require_login() -> dict:
    """Show the login page until the user signs in. Returns the logged-in user dict."""
    if st.session_state.get("user"):
        return st.session_state["user"]

    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        st.markdown("<h1 style='text-align:center'>🎓 Student Performance<br>Prediction</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align:center;color:gray'>Please log in to continue</p>", unsafe_allow_html=True)
        t_login, t_reg = st.tabs(["🔐 Login", "📝 Register"])

        with t_login:
            locked = st.session_state.get("failed", 0) >= MAX_ATTEMPTS
            with st.form("login_form"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                go = st.form_submit_button("Login", type="primary", disabled=locked)
            if locked:
                st.error("Too many failed attempts. Refresh the page to try again.")
            elif go:
                user = verify_login(u, p)
                if user:
                    st.session_state["user"] = user
                    st.session_state["failed"] = 0
                    st.rerun()
                else:
                    st.session_state["failed"] = st.session_state.get("failed", 0) + 1
                    left = MAX_ATTEMPTS - st.session_state["failed"]
                    st.error(f"Incorrect username or password. Attempts left: {left}")

        with t_reg:
            with st.form("register_form"):
                name = st.text_input("Full name")
                ru = st.text_input("Choose a username")
                rp = st.text_input("Choose a password", type="password")
                rc = st.text_input("Confirm password", type="password")
                reg = st.form_submit_button("Create account")
            if reg:
                ok, msg = register_user(ru, name, rp, rc)
                (st.success if ok else st.error)(msg)
    st.stop()


def sidebar_user_box(user: dict) -> None:
    with st.sidebar:
        st.markdown(f"### 👤 {user['name']}")
        st.caption(f"Username: `{user['username']}` · Role: **{user['role']}**")
        if st.button("Logout"):
            st.session_state.clear()
            st.rerun()
