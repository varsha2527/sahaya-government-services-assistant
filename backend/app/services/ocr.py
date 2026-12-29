
import io
import os
import re
import shutil
from abc import ABC, abstractmethod
from datetime import datetime

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
from pypdf import PdfReader


class OCRError(ValueError):
    pass


class OCRUnavailable(OCRError):
    pass


class OCRProvider(ABC):
    @abstractmethod
    def extract(self, raw: bytes, language: str) -> tuple[str, float]: ...


class TesseractProvider(OCRProvider):
    languages = {"en": "eng", "kn": "kan", "hi": "hin"}

    def extract(self, raw: bytes, language: str) -> tuple[str, float]:
        import pytesseract

        tesseract_cmd = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")

        if not tesseract_cmd:
            raise OCRUnavailable(
                "Tesseract OCR is not installed. Please install Tesseract."
            )

        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        lang = self.languages[language]
        available = pytesseract.get_languages(config="")

        if lang not in available:
            raise OCRUnavailable(
                f"Tesseract language '{lang}' is not installed. Type details instead."
            )

        try:
            with Image.open(io.BytesIO(raw)) as original:
                if original.width * original.height > 20_000_000:
                    raise OCRError(
                        "Image is too large. Use an image under 20 megapixels."
                    )

                image = ImageOps.exif_transpose(original).convert("L")
                image = ImageOps.autocontrast(
                    image.filter(ImageFilter.MedianFilter(3))
                )

                # Correct coarse orientation when Tesseract can identify enough text.
                try:
                    orientation = pytesseract.image_to_osd(
                        image,
                        output_type=pytesseract.Output.DICT,
                        timeout=10,
                    )

                    if orientation["rotate"]:
                        image = image.rotate(
                            -orientation["rotate"],
                            expand=True,
                            fillcolor=255,
                        )

                except pytesseract.TesseractError:
                    pass

                # Select a small deskew correction by maximising horizontal text projection.
                thumb = image.copy()
                thumb.thumbnail((1200, 1200))

                def score(angle):
                    rotated = thumb.rotate(angle, fillcolor=255).point(
                        lambda p: 0 if p < 160 else 255
                    )

                    width, height = rotated.size
                    pixels = list(rotated.getdata())

                    rows = [
                        sum(
                            255 - p
                            for p in pixels[y * width:(y + 1) * width]
                        )
                        for y in range(height)
                    ]

                    return sum(
                        (b - a) ** 2
                        for a, b in zip(rows, rows[1:], strict=False)
                    )

                angle = max(range(-3, 4), key=score)

                image = image.rotate(
                    angle,
                    expand=True,
                    fillcolor=255,
                )

                image = image.point(lambda p: 0 if p < 165 else 255)

                result = pytesseract.image_to_data(
                    image,
                    lang=lang,
                    output_type=pytesseract.Output.DICT,
                    timeout=30,
                )

                words = [
                    str(v)
                    for v in result["text"]
                    if str(v).strip()
                ]

                confidence = [
                    float(v)
                    for v in result["conf"]
                    if float(v) >= 0
                ]

                # Preserve line boundaries for regex field extraction.
                lines: dict[tuple, list[str]] = {}

                for i, word in enumerate(result["text"]):
                    if str(word).strip():
                        key = (
                            result["block_num"][i],
                            result["par_num"][i],
                            result["line_num"][i],
                        )

                        lines.setdefault(key, []).append(word)

                if not words:
                    raise OCRError(
                        "No readable text found. Try a clearer image or type your details."
                    )

                return "\n".join(
                    " ".join(words)
                    for words in lines.values()
                ), min(
                    0.95,
                    sum(confidence) / max(1, len(confidence)) / 100,
                )

        except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise OCRError(
                "The file is not a supported, readable image."
            ) from exc

        except RuntimeError as exc:
            raise OCRError(
                "Scanning timed out. Try a smaller, clearer image."
            ) from exc


def extract_text(raw: bytes, suffix: str, language: str) -> tuple[str, float]:
    if suffix == ".txt":
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise OCRError(
                "Text samples must use UTF-8 encoding."
            ) from exc

        if "SYNTHETIC SAMPLE" not in text[:200]:
            raise OCRError(
                "Text upload is only for marked SYNTHETIC SAMPLE documents."
            )

        return text[:40000], 0.99

    if suffix == ".pdf":
        try:
            import pymupdf as fitz

            reader = PdfReader(io.BytesIO(raw))

            if reader.is_encrypted or len(reader.pages) > 5:
                raise OCRError(
                    "Use an unencrypted PDF with at most five pages."
                )

            pdf = fitz.open(stream=raw, filetype="pdf")
            extracted_pages = []
            confidences = []

            try:
                for page in pdf:
                    text = page.get_text("text").strip()

                    if text:
                        extracted_pages.append(text)
                        confidences.append(0.85)

                    else:
                        pix = page.get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            alpha=False,
                        )

                        image_bytes = pix.tobytes("png")

                        page_text, confidence = TesseractProvider().extract(
                            image_bytes,
                            language,
                        )

                        extracted_pages.append(page_text)
                        confidences.append(confidence)

            finally:
                pdf.close()

            result = "\n".join(extracted_pages).strip()

            if not result:
                raise OCRError(
                    "No readable text found. Try a clearer PDF."
                )

            return (
                result[:40000],
                sum(confidences) / len(confidences),
            )

        except OCRError:
            raise

        except Exception as exc:
            raise OCRError(
                "The PDF could not be read. Try another PDF."
            ) from exc

    return TesseractProvider().extract(raw, language)


# Fixed field names prevent instructions embedded in uploaded text from becoming actions.
FIELD_LABELS = {
    "name": ["name", "ಹೆಸರು", "नाम"],
    "age": ["age", "ವಯಸ್ಸು", "आयु"],
    "occupation": ["occupation", "ಉದ್ಯೋಗ", "व्यवसाय"],
    "state": ["state", "ರಾಜ್ಯ", "राज्य"],
    "annual_income": ["annual income", "ವಾರ್ಷಿಕ ಆದಾಯ", "वार्षिक आय"],
    "monthly_income": ["monthly income", "ಮಾಸಿಕ ಆದಾಯ", "मासिक आय"],
    "principal": ["loan amount", "ಸಾಲದ ಮೊತ್ತ", "ऋण राशि"],
    "annual_rate": ["annual rate", "ವಾರ್ಷಿಕ ದರ", "वार्षिक दर"],
    "months": ["tenure months", "ಅವಧಿ ತಿಂಗಳು", "अवधि महीने"],
    "processing_fee": ["processing fee", "ಪ್ರಕ್ರಿಯಾ ಶುಲ್ಕ", "प्रसंस्करण शुल्क"],
    "aadhaar": ["aadhaar", "ಆಧಾರ್", "आधार"],
    "pan": ["pan", "ಪ್ಯಾನ್", "पैन"],
    "phone": ["phone", "ದೂರವಾಣಿ", "फोन"],
    "account_number": ["account number", "ಖಾತೆ ಸಂಖ್ಯೆ", "खाता संख्या"],
    "ifsc": ["ifsc"],
    "pincode": ["pincode", "ಪಿನ್ ಕೋಡ್", "पिन कोड"],
    "date": ["date", "ದಿನಾಂಕ", "तारीख"],
}


TYPE_FIELDS = {
    "id_proof": {
        "name", "age", "state", "aadhaar", "pan",
        "phone", "pincode", "date",
    },
    "income_certificate": {
        "name", "age", "state", "occupation",
        "annual_income", "date",
    },
    "bank_passbook": {
        "name", "account_number", "ifsc", "date",
    },
    "salary_slip": {
        "name", "occupation", "monthly_income", "pan", "date",
    },
    "loan_offer": {
        "name", "principal", "annual_rate",
        "months", "processing_fee", "date",
    },
}


def valid_field(name: str, value: str) -> bool:
    patterns = {
        "pan": r"[A-Z]{5}\d{4}[A-Z]",
        "ifsc": r"[A-Z]{4}0[A-Z0-9]{6}",
        "pincode": r"[1-9]\d{5}",
        "phone": r"[6-9]\d{9}",
        "aadhaar": r"\d{12}",
        "account_number": r"\d{9,18}",
        "age": r"\d{1,3}",
        "months": r"\d{1,3}",
    }

    if name in patterns:
        return bool(
            re.fullmatch(
                patterns[name],
                re.sub(r"[ -]", "", value),
            )
        )

    if name in {
        "principal",
        "annual_income",
        "monthly_income",
        "annual_rate",
        "processing_fee",
    }:
        return bool(
            re.fullmatch(
                r"\d+(?:\.\d{1,2})?",
                value.replace(",", ""),
            )
        )

    if name == "date":
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return False

    return bool(value.strip())


def extract_fields(
    text: str,
    document_type: str,
    confidence: float,
) -> list[dict]:

    if document_type not in TYPE_FIELDS:
        raise ValueError("Unsupported document type.")

    fields = {}

    # Keep the existing label-based extraction for all document types.
    for name, labels in FIELD_LABELS.items():
        if name not in TYPE_FIELDS[document_type]:
            continue

        pattern = (
            r"^\s*(?:"
            + "|".join(re.escape(label) for label in labels)
            + r")\s*[:：]\s*(.{1,300})$"
        )

        matches = re.findall(
            pattern,
            text,
            flags=re.I | re.M,
        )

        if matches:
            value = matches[0].strip()

            if name == "date":
                for fmt in (
                    "%d/%m/%Y",
                    "%d-%m-%Y",
                    "%Y-%m-%d",
                ):
                    try:
                        value = datetime.strptime(
                            value,
                            fmt,
                        ).strftime("%Y-%m-%d")
                        break
                    except ValueError:
                        pass

            if valid_field(name, value):
                certainty = min(
                    confidence,
                    0.55 if len(matches) > 1 else 1,
                )

                fields[name] = {
                    "name": name,
                    "value": value,
                    "confidence": round(certainty, 2),
                }

    # Special extraction for Karnataka income certificates.
    if document_type == "income_certificate":

        # Extract family annual income.
        income_match = re.search(
            r"family\s+annual\s+income"
            r".{0,150}?\b(?:is\s*)?([\d,]{4,})",
            text,
            flags=re.I | re.S,
        )

        if income_match:
            value = income_match.group(1).replace(",", "")

            if valid_field("annual_income", value):
                fields["annual_income"] = {
                    "name": "annual_income",
                    "value": value,
                    "confidence": round(
                        min(confidence, 0.85),
                        2,
                    ),
                }

        # Extract applicant name from the certificate wording.
        name_match = re.search(
            r"certify\s+that\s+"
            r"(?:Kumari\.?\s*|Sri\.?\s*|Smt\.?\s*)?"
            r"([A-Za-z][A-Za-z .]{1,70}?)"
            r"\s+D[./]?\s*[o0]\b",
            text,
            flags=re.I,
        )

        if name_match:
            value = name_match.group(1).strip(" .,")

            fields["name"] = {
                "name": "name",
                "value": value,
                "confidence": round(
                    min(confidence, 0.70),
                    2,
                ),
            }

    return list(fields.values())
