import sys
from src.exception import CustomException


def test_custom_exception_includes_original_message_and_location():
    try:
        raise ValueError("deliberate test error")
    except ValueError as error:
        wrapped = CustomException(error, sys)

    message = str(wrapped)
    assert "deliberate test error" in message
    assert "test_exception.py" in message
    assert "line" in message
