import pytest
import auth


@pytest.fixture(autouse=True)
def temp_users(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "USERS_FILE", str(tmp_path / "users.json"))


def test_demo_accounts_can_login():
    assert auth.verify_login("admin", "Admin@123")["role"] == "admin"
    assert auth.verify_login("teacher", "Teacher@123")["role"] == "teacher"


def test_wrong_password_and_unknown_user_rejected():
    assert auth.verify_login("admin", "wrong") is None
    assert auth.verify_login("nobody", "x") is None


def test_password_is_not_stored_in_plain_text():
    users = auth.load_users()
    assert "Admin@123" not in str(users)
    assert len(users["admin"]["hash"]) == 64


def test_register_then_login():
    ok, _ = auth.register_user("Milam_01", "Milam Jana", "secret1", "secret1")
    assert ok
    assert auth.verify_login("milam_01", "secret1")["name"] == "Milam Jana"


def test_registration_validation():
    assert not auth.register_user("ab", "X", "secret1", "secret1")[0]          # short username
    assert not auth.register_user("valid_user", "X", "123", "123")[0]          # short password
    assert not auth.register_user("valid_user", "X", "secret1", "other")[0]    # mismatch
    assert auth.register_user("dup_user", "X", "secret1", "secret1")[0]
    assert not auth.register_user("dup_user", "X", "secret1", "secret1")[0]    # duplicate


def test_admin_cannot_be_deleted():
    auth.load_users()
    assert not auth.delete_user("admin")
