import base64
import binascii
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from engagement_model import predict


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_REQUEST_SIZE = 12 * 1024 * 1024
MAX_IMAGE_SIZE = 8 * 1024 * 1024


def _optional_count(value, field_name):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a non-negative number.") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} must be a non-negative number.")
    return number


class EngagementHandler(BaseHTTPRequestHandler):
    server_version = "PostPulse/1.0"

    def _send_json(self, status, payload):
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if urlsplit(self.path).path not in ("/", "/index.html"):
            self.send_error(404)
            return
        page_path = os.path.join(PROJECT_DIR, "index.html")
        with open(page_path, "rb") as page:
            content = page.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            self.send_error(404)
            return
        content_length = self.headers.get("Content-Length")
        try:
            length = int(content_length)
        except (TypeError, ValueError):
            self._send_json(400, {"error": "A valid Content-Length header is required."})
            return
        if length < 0 or length > MAX_REQUEST_SIZE:
            self._send_json(413, {"error": "Request is too large."})
            return

        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")

            post_text = payload.get("content")
            if not isinstance(post_text, str) or not post_text.strip():
                raise ValueError("Write some post text before grading it.")
            if len(post_text) > 12000:
                raise ValueError("Post text must be 12,000 characters or fewer.")

            followers = _optional_count(payload.get("followers"), "Followers")
            days_ago = _optional_count(payload.get("days_ago"), "Post age")
            metadata = {
                name: _optional_count(payload.get(name), label)
                for name, label in (
                    ("user_posts", "Author posts"),
                    ("user_articles", "Author articles"),
                )
                if payload.get(name) not in (None, "")
            }

            image_data = None
            image_value = payload.get("image")
            if image_value:
                if not isinstance(image_value, str):
                    raise ValueError("Image must be a PNG, JPEG, or WebP upload.")
                header, separator, encoded_image = image_value.partition(",")
                if (
                    not separator
                    or header not in (
                        "data:image/png;base64",
                        "data:image/jpeg;base64",
                        "data:image/webp;base64",
                    )
                ):
                    raise ValueError("Upload a PNG, JPEG, or WebP image.")
                try:
                    image_data = base64.b64decode(encoded_image, validate=True)
                except (binascii.Error, ValueError) as error:
                    raise ValueError("Uploaded image data is invalid.") from error
                if len(image_data) > MAX_IMAGE_SIZE:
                    raise ValueError("Image must be 8 MB or smaller.")

            # days_ago is accepted for compatibility but ignored: a draft has no age.
            predictions = predict(
                post_text,
                followers=followers,
                has_image=image_data is not None,
                metadata=metadata,
            )
            self._send_json(200, predictions)
        except (json.JSONDecodeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
        except RuntimeError as error:
            self._send_json(503, {"error": str(error)})
        except Exception:
            self.log_error("Prediction request failed")
            self._send_json(500, {"error": "Prediction failed. Check the server console."})

    def log_message(self, format_string, *args):
        print("%s - %s" % (self.address_string(), format_string % args))


def main():
    host = os.environ.get("POSTPULSE_HOST", "127.0.0.1")
    port = int(os.environ.get("POSTPULSE_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), EngagementHandler)
    print(f"PostPulse is ready at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping PostPulse.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
