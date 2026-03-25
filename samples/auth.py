"""
samples/auth.py

Sample Python file used for demos and integration testing.
Represents a simple authentication module with a clear call chain.
"""


def authenticate(request):
    """Top-level auth entry point."""
    token = extract_token(request)
    return validate_token(token)


def extract_token(request):
    """Pull the Bearer token from the Authorization header."""
    return request.headers.get("Authorization", "").split(" ")[-1]


def validate_token(token):
    """Validate a JWT token — raises on failure."""
    if not token:
        raise ValueError("Missing token")
    return decode_jwt(token)


def decode_jwt(token):
    """Decode and verify a JWT. (stub)"""
    pass


def get_profile(request):
    """Fetch the current user's profile — requires auth."""
    authenticate(request)


def admin_panel(request):
    """Admin dashboard — requires auth."""
    authenticate(request)
