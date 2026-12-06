users = {}


def register_user(username: str, password: str):
    if username in users:
        return {"error": "User already exists"}

    users[username] = password

    return {"message": "User registered successfully"}


def authenticate_user(username: str, password: str):
    if username not in users:
        return False

    return users[username] == password


def get_user(username: str):
    return users.get(username)
