import pytest
from model.database import Database

@pytest.fixture
def db():
  database = Database(":memory:")   # in RAM, never touches data/database.db
  yield database                    # the test runs here
  database.close()                  # cleanup after each test

def test_register_then_login_succeeds(db):
  assert db.add_user("alice", "secret") is True
  assert db.verify_user("alice", "secret") is not None

def test_wrong_password_fails(db):
  assert db.add_user("alice", "secret") is True
  assert db.verify_user("alice", "wrong_password") is None

def test_register_duplicate_username_fails(db):
  assert db.add_user("alice", "secret") is True
  assert db.add_user("alice", "another_secret") is False

def test_user_cannot_see_another_users_grasps(db):
  assert db.add_user("alice", "secret") is True
  assert db.add_user("bob", "secret") is True
  alice_id = db.verify_user("alice", "secret")
  bob_id = db.verify_user("bob", "secret")
  db.save_grasp(alice_id, "gripper1", "object1", (1, 2, 3, 0, 0, 0), True)
  db.save_grasp(bob_id, "gripper2", "object2", (4, 5, 6, 0, 0, 0), False)
  alice_grasps = db.get_grasps(alice_id)
  bob_grasps = db.get_grasps(bob_id)
  assert len(alice_grasps) == 1
  assert len(bob_grasps) == 1
  assert alice_grasps[0]["gripper"] == "gripper1"
  assert bob_grasps[0]["gripper"] == "gripper2"

def test_register_empty_username_or_password_fails(db):
  assert db.add_user("", "secret") is False
  assert db.add_user("alice", "") is False
