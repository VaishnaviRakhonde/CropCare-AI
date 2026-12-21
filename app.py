
import os
import sqlite3
import uuid
import json
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from urllib.parse import urlparse

import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    jsonify,
    send_from_directory,
    send_file
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from services.weather_service import get_weather


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

BASE = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE, ".env"), override=True)

app = Flask(__name__)

app.secret_key = os.environ.get(
    "CROPCARE_SECRET",
    "cropcare-development-key-change-before-deployment"
)

DB = os.path.join(BASE, "cropcare.db")

MODEL_PATH = os.path.join(
    BASE, "models", "crop_disease_model.keras"
)
# Crop Recommendation ML Model
CROP_RECOMMENDATION_MODEL_PATH = os.path.join(
    BASE, "models", "crop_recommendation_model.pkl"
)

CROP_NAMES_PATH = os.path.join(
    BASE, "models", "recommended_crop_names.txt"
)

_crop_recommendation_model = None
_recommended_crop_names = None

CLASS_FILE = os.path.join(
    BASE, "models", "class_names.txt"
)

UPLOAD_FOLDER = os.path.join(BASE, "uploads")

ALLOWED = {"jpg", "jpeg", "png", "webp"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Enable secure cookies when deployed over HTTPS.
app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get("FLASK_ENV") == "production"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

_model = None
_class_names = None


# =====================================================
# 2. GROQ API CONFIGURATION
# =====================================================

GROQ_MODEL = os.environ.get(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

_groq_client = None


def get_groq_client():
    """Create the Groq client only when required."""

    global _groq_client

    if _groq_client is not None:
        return _groq_client

    api_key = os.environ.get("GROQ_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError("Groq API key is missing from .env.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI package is missing. Run: pip install openai"
        ) from exc

    _groq_client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=60.0,
        max_retries=1
    )

    return _groq_client


# =====================================================
# 3. LANGUAGE SUPPORT - ENGLISH / HINDI
# =====================================================

TRANSLATIONS_FOLDER = os.path.join(BASE, "translations")

SUPPORTED_LANGUAGES = {"en", "hi"}

BUILTIN_TRANSLATIONS = {
    "en": {
        "unsupported_language": "Unsupported language selection.",
        "account_inactive": "Your account is inactive. Contact administrator.",
        "admin_access_required": "Administrator access required.",
        "registration_required": "Enter all details. Password must contain at least 8 characters.",
        "email_exists": "An account with this email already exists.",
        "use_admin_login": "Please use administrator login.",
        "incorrect_credentials": "Incorrect email or password.",
        "admin_invalid_credentials": "Invalid administrator email or password.",
        "select_leaf_image": "Please select a leaf image.",
        "invalid_image_type": "Upload a JPG, JPEG, PNG or WEBP image.",
        "invalid_filename": "Invalid image filename.",
        "image_processing_error": "Could not process this image. Please upload a valid, clear crop-leaf photo.",
        "low_confidence": "The model prediction has limited confidence. Upload a clearer image and obtain expert confirmation.",
        "farmer_status_updated": "Farmer account status updated.",
        "farmer_not_found": "Farmer account not found.",
        "admin_logout_success": "Admin logged out successfully.",
        "image_too_large": "Image is too large. Maximum upload size is 8 MB.",
        "image_not_found": "Image not found or access denied.",
        "weather_unavailable": "Weather information is currently unavailable.",
        "weather_error": "Unable to retrieve weather information. Please try again.",
        "enter_city": "Please enter a city name.",
        "chat_empty": "Please enter your question.",
        "chat_too_long": "Your question must be 2000 characters or fewer.",
        "chat_error": "I couldn't get an answer right now. Please try again shortly.",
        "chat_config_error": "Chatbot configuration error. Please contact the administrator.",

        "home": "Home",
        "features": "Features",
        "dashboard": "Dashboard",
        "login": "Login",
        "register": "Register",
        "get_started": "Get Started",
        "logout": "Logout",
        "detection": "Disease Detection",
        "history": "History",
        "admin": "Admin",
        "farmers": "Farmers",

        "welcome": "Welcome to CropCare AI",
        "healthy_crops": "Healthy crops.",
        "stronger_harvests": "Stronger harvests.",
        "start_detecting": "Start detecting",
        "explore": "Explore how it works",

        "email": "Email Address",
        "password": "Password",
        "name": "Full Name",
        "create_account": "Create Account",
        "already_account": "Already have an account?",
        "no_account": "Don't have an account?",

        "crop_detection": "Crop Disease Detection",
        "upload": "Upload Crop Leaf Image",
        "select_image": "Select Your Leaf Image",
        "supported_formats": "Supported formats: JPG, JPEG, PNG and WEBP.",
        "analyze": "Analyze Leaf Image",
        "result": "AI Detection Result",
        "confidence": "AI Confidence",
        "disease_info": "Disease Information",
        "crop_name": "Crop Name",
        "disease_name": "Disease Name",
        "disease_type": "Disease Type",
        "symptoms": "Symptoms",
        "causes": "Causes",
        "treatment": "Treatment",
        "medicines": "Medicines",
        "prevention": "Prevention",
        "advisory": "Farmer Advisory",

        "total_scans": "Total Scans",
        "healthy_results": "Healthy Results",
        "recent_scans": "Recent Crop Scans",
        "view_history": "View History",

        "admin_dashboard": "Admin Dashboard",
        "total_farmers": "Total Farmers",
        "active_farmers": "Active Farmers",
        "disease_results": "Disease Results",
        "manage_farmers": "Manage Registered Farmers",
        "farmer": "Farmer",
        "image": "Image",
        "prediction": "Prediction",
        "date": "Date",
        "status": "Status",
        "action": "Action",
        "active": "Active",
        "inactive": "Inactive",
        "activate": "Activate",
        "deactivate": "Deactivate",


        "analytics": "Crop Analytics",
"analytics_title": "Crop Disease Analytics & Reports",
"diseased_results": "Diseased Crops",
"average_confidence": "Average Confidence",
"disease_distribution": "Disease Distribution",
"monthly_scans": "Monthly Detection Activity",
"download_report": "Download PDF Report",
"no_analytics": "No detection records available yet.",
"analytics_report": "CropCare AI Analytics Report",
"scan_count": "Number of Scans",

        "healthy": "Healthy",
        "fungal_disease": "Fungal disease"


    },

    "hi": {
        "unsupported_language": "असमर्थित भाषा का चयन किया गया है।",
        "account_inactive": "आपका खाता निष्क्रिय है। कृपया व्यवस्थापक से संपर्क करें।",
        "admin_access_required": "व्यवस्थापक की अनुमति आवश्यक है।",
        "registration_required": "सभी जानकारी भरें। पासवर्ड कम से कम 8 अक्षरों का होना चाहिए।",
        "email_exists": "इस ईमेल से पहले से एक खाता मौजूद है।",
        "use_admin_login": "कृपया व्यवस्थापक लॉगिन का उपयोग करें।",
        "incorrect_credentials": "ईमेल या पासवर्ड गलत है।",
        "admin_invalid_credentials": "व्यवस्थापक का ईमेल या पासवर्ड गलत है।",
        "select_leaf_image": "कृपया पत्ती की तस्वीर चुनें।",
        "invalid_image_type": "JPG, JPEG, PNG या WEBP तस्वीर अपलोड करें।",
        "invalid_filename": "तस्वीर का फ़ाइल नाम मान्य नहीं है।",
        "image_processing_error": "तस्वीर संसाधित नहीं हो सकी। कृपया फसल की पत्ती की साफ़ तस्वीर अपलोड करें।",
        "low_confidence": "मॉडल की भविष्यवाणी पर विश्वास सीमित है। अधिक साफ़ तस्वीर अपलोड करें और विशेषज्ञ से पुष्टि करवाएँ।",
        "farmer_status_updated": "किसान खाते की स्थिति अपडेट कर दी गई है।",
        "farmer_not_found": "किसान का खाता नहीं मिला।",
        "admin_logout_success": "व्यवस्थापक सफलतापूर्वक लॉग आउट हो गया।",
        "image_too_large": "तस्वीर बहुत बड़ी है। अधिकतम अपलोड आकार 8 MB है।",
        "image_not_found": "तस्वीर नहीं मिली या इसे देखने की अनुमति नहीं है।",
        "weather_unavailable": "मौसम की जानकारी अभी उपलब्ध नहीं है।",
        "weather_error": "मौसम की जानकारी प्राप्त नहीं हो सकी। कृपया दोबारा प्रयास करें।",
        "enter_city": "कृपया शहर का नाम दर्ज करें।",
        "chat_empty": "कृपया अपना प्रश्न लिखें।",
        "chat_too_long": "आपका प्रश्न 2000 अक्षरों से छोटा होना चाहिए।",
        "chat_error": "अभी उत्तर नहीं मिल पाया। कृपया थोड़ी देर बाद फिर कोशिश करें।",
        "chat_config_error": "चैटबॉट की सेटिंग में समस्या है। कृपया व्यवस्थापक से संपर्क करें।",

        "home": "होम",
        "features": "विशेषताएं",
        "dashboard": "डैशबोर्ड",
        "login": "लॉगिन",
        "register": "पंजीकरण",
        "get_started": "शुरू करें",
        "logout": "लॉगआउट",
        "detection": "रोग का पता लगाएं",
        "history": "इतिहास",
        "admin": "व्यवस्थापक",
        "farmers": "किसान",

        "welcome": "CropCare AI में आपका स्वागत है",
        "healthy_crops": "स्वस्थ फसलें।",
        "stronger_harvests": "बेहतर पैदावार।",
        "start_detecting": "जांच शुरू करें",
        "explore": "जानें यह कैसे काम करता है",

        "email": "ईमेल पता",
        "password": "पासवर्ड",
        "name": "पूरा नाम",
        "create_account": "खाता बनाएं",
        "already_account": "क्या आपका पहले से खाता है?",
        "no_account": "क्या आपका खाता नहीं है?",

        "crop_detection": "फसल रोग की पहचान",
        "upload": "फसल के पत्ते की तस्वीर अपलोड करें",
        "select_image": "अपने पत्ते की तस्वीर चुनें",
        "supported_formats": "समर्थित प्रारूप: JPG, JPEG, PNG और WEBP।",
        "analyze": "पत्ते की जांच करें",
        "result": "AI जांच का परिणाम",
        "confidence": "AI का विश्वास स्तर",
        "disease_info": "रोग की जानकारी",
        "crop_name": "फसल का नाम",
        "disease_name": "रोग का नाम",
        "disease_type": "रोग का प्रकार",
        "symptoms": "लक्षण",
        "causes": "कारण",
        "treatment": "उपचार",
        "medicines": "दवाइयाँ",
        "prevention": "बचाव",
        "advisory": "किसानों के लिए सलाह",

        "total_scans": "कुल जांच",
        "healthy_results": "स्वस्थ परिणाम",
        "recent_scans": "हाल की फसल जांच",
        "view_history": "इतिहास देखें",

        "admin_dashboard": "व्यवस्थापक डैशबोर्ड",
        "total_farmers": "कुल किसान",
        "active_farmers": "सक्रिय किसान",
        "disease_results": "रोग के परिणाम",
        "manage_farmers": "पंजीकृत किसानों का प्रबंधन",
        "farmer": "किसान",
        "image": "तस्वीर",
        "prediction": "पूर्वानुमान",
        "date": "तारीख",
        "status": "स्थिति",
        "action": "कार्यवाही",
        "active": "सक्रिय",
        "inactive": "निष्क्रिय",
        "activate": "सक्रिय करें",
        "deactivate": "निष्क्रिय करें",

        "analytics": "फसल विश्लेषण",
"analytics_title": "फसल रोग विश्लेषण और रिपोर्ट",
"diseased_results": "रोगग्रस्त फसलें",
"average_confidence": "औसत विश्वास स्तर",
"disease_distribution": "रोगों का वितरण",
"monthly_scans": "मासिक जांच गतिविधि",
"download_report": "PDF रिपोर्ट डाउनलोड करें",
"no_analytics": "अभी तक जांच का कोई रिकॉर्ड उपलब्ध नहीं है।",
"analytics_report": "CropCare AI विश्लेषण रिपोर्ट",
"scan_count": "जांच की संख्या",

        "healthy": "स्वस्थ",
        "fungal_disease": "फफूंद जनित रोग"
    }
}


def load_translations(language):
    if language not in SUPPORTED_LANGUAGES:
        language = "en"

    selected = dict(BUILTIN_TRANSLATIONS[language])

    file_path = os.path.join(
        TRANSLATIONS_FOLDER,
        f"{language}.json"
    )

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            file_data = json.load(file)

        if isinstance(file_data, dict):
            selected.update(file_data)

    except (FileNotFoundError, json.JSONDecodeError, OSError) as error:
        app.logger.info(
            "Using built-in %s translations: %s",
            language,
            error
        )

    return selected


def tr(key, default=None):
    language = session.get("language", "en")
    translations = load_translations(language)

    return translations.get(
        key,
        default if default is not None else key
    )


@app.before_request
def ensure_language():
    language = session.get("language", "en")

    if language not in SUPPORTED_LANGUAGES:
        session["language"] = "en"


@app.context_processor
def inject_translations():
    language = session.get("language", "en")

    if language not in SUPPORTED_LANGUAGES:
        language = "en"

    return {
        "t": load_translations(language),
        "current_language": language
    }


def clear_session_preserving_language():
    selected_language = session.get("language", "en")

    session.clear()

    session["language"] = (
        selected_language
        if selected_language in SUPPORTED_LANGUAGES
        else "en"
    )


@app.route("/set_language/<language>")
def set_language(language):
    if language not in SUPPORTED_LANGUAGES:
        flash(tr("unsupported_language"), "error")
        return redirect(url_for("home"))

    session["language"] = language

    referrer = request.referrer

    if referrer:
        parsed = urlparse(referrer)

        if parsed.netloc == request.host:
            return redirect(referrer)

    return redirect(url_for("home"))


# =====================================================
# 4. DISEASE ADVISORY INFORMATION
# =====================================================

DISEASE_GUIDES = {
    "healthy": {
        "type": "Healthy",
        "symptoms": "The model classified the submitted leaf as healthy. This does not guarantee that the whole plant is disease-free.",
        "causes": "No target disease was identified by the model in this image.",
        "treatment": "No disease treatment is indicated from this prediction. Continue normal crop care.",
        "medicines": "No pesticide or fungicide is recommended for a healthy leaf.",
        "prevention": "Use healthy planting material, balanced nutrition, suitable irrigation and regular field monitoring.",
        "advisory": "Inspect the crop regularly and compare any new symptoms with a local agricultural expert."
    },
    "apple scab": {
        "type": "Fungal disease",
        "symptoms": "Olive-green to dark, scabby spots on leaves; lesions may also develop on fruit.",
        "causes": "Usually caused by Venturia inaequalis. Infection is favored by wet foliage and susceptible apple varieties.",
        "treatment": "Collect fallen infected leaves, prune for air movement and remove affected fruit where practical.",
        "medicines": "Fungicides such as captan, mancozeb or other apple-scab products may be used only if currently registered for apple and recommended locally. Confirm the product label and pre-harvest interval.",
        "prevention": "Maintain orchard sanitation, avoid dense canopy growth and monitor during wet periods.",
        "advisory": "Check both leaf surfaces and fruit. Ask a horticulture officer for a locally approved spray schedule before applying chemicals."
    },
    "black rot": {
        "type": "Fungal disease",
        "symptoms": "Dark or brown leaf lesions; depending on the crop, fruit or other plant parts may also rot.",
        "causes": "A crop-dependent fungal disease. Apple and grape black rot are caused by different pathogens, so confirm the crop and symptoms.",
        "treatment": "Remove infected fruit and plant debris where appropriate, prune affected material and improve airflow.",
        "medicines": "There is no single medicine suitable for both apple and grape black rot. Use only a fungicide registered for the specific crop and disease after local confirmation.",
        "prevention": "Use clean planting material, remove mummified fruit and maintain orchard or vineyard sanitation.",
        "advisory": "The crop name matters: compare symptoms with an agriculture or horticulture officer before selecting a fungicide."
    },
    "cedar apple rust": {
        "type": "Fungal disease",
        "symptoms": "Yellow-orange spots on apple leaves; orange fungal structures may appear on the underside.",
        "causes": "Caused by Gymnosporangium rust fungi, which use apple and juniper/cedar hosts during their life cycle.",
        "treatment": "Monitor new leaves and manage alternate hosts only where practical and locally recommended.",
        "medicines": "Use only a currently registered apple-rust fungicide recommended by a local horticulture officer. No dose is supplied because formulations differ.",
        "prevention": "Use suitable varieties where available and monitor orchards during infection periods.",
        "advisory": "Check the underside of leaves and confirm the diagnosis before spraying."
    },
    "powdery mildew": {
        "type": "Fungal disease",
        "symptoms": "White, powder-like growth on leaf surfaces, sometimes with curling, yellowing or distorted growth.",
        "causes": "Caused by powdery mildew fungi; the pathogen differs among cherry, squash and other crops.",
        "treatment": "Remove severely affected material where practical, improve airflow and avoid excessive nitrogen.",
        "medicines": "Sulphur-based or other powdery-mildew products may be options only when registered for the exact crop. Check crop safety and label directions; sulphur can injure some crops in hot weather or near oil sprays.",
        "prevention": "Provide suitable plant spacing, monitor new growth and use healthy planting material.",
        "advisory": "Confirm the crop and disease first. Ask the local KVK or horticulture officer for an approved product and timing."
    },
    "gray leaf spot": {
        "type": "Fungal disease",
        "symptoms": "Long, rectangular tan-to-gray lesions on maize leaves, often limited by leaf veins.",
        "causes": "Associated with Cercospora species and favored by humid conditions and infected crop residue.",
        "treatment": "Rotate crops, manage infected residues and use locally recommended tolerant hybrids.",
        "medicines": "A fungicide is not automatically required. Use only a product registered for maize gray leaf spot when a local agronomist recommends it.",
        "prevention": "Practice crop rotation, residue management and regular field scouting.",
        "advisory": "Look for rectangular lesions aligned with veins and seek local confirmation before spraying."
    },
    "common rust": {
        "type": "Fungal disease",
        "symptoms": "Small reddish-brown raised pustules on maize leaves.",
        "causes": "Caused by Puccinia rust fungi and spread by airborne spores.",
        "treatment": "Monitor disease severity and use locally recommended resistant hybrids where available.",
        "medicines": "Use a maize rust fungicide only if currently registered and recommended for the crop and region.",
        "prevention": "Select suitable hybrids and scout fields regularly, especially during favorable weather.",
        "advisory": "Check whether the spots are raised rust pustules. Obtain local advice before chemical treatment."
    },
    "northern leaf blight": {
        "type": "Fungal disease",
        "symptoms": "Large, elongated cigar-shaped gray-green or brown lesions on maize leaves.",
        "causes": "Caused by Exserohilum turcicum and favored by prolonged leaf wetness.",
        "treatment": "Rotate crops, manage infected residues and select tolerant maize hybrids.",
        "medicines": "Use only a product registered for northern leaf blight in maize when recommended by a local agronomist.",
        "prevention": "Avoid continuous maize cultivation where rotation is possible and monitor lower leaves.",
        "advisory": "Compare lesion shape with other leaf spots and confirm the disease before spraying."
    },
    "esca": {
        "type": "Grapevine trunk disease complex",
        "symptoms": "Leaf tiger-stripe discoloration, interveinal yellowing or browning, and possible decline of shoots or vines.",
        "causes": "Associated with a complex of wood-colonizing fungi in grapevines.",
        "treatment": "Have affected vines inspected; prune and manage infected wood using locally recommended sanitation practices.",
        "medicines": "There is no reliable universal curative foliar medicine for Esca. Do not apply a general fungicide as a cure.",
        "prevention": "Use healthy planting material, sanitize pruning tools and protect pruning wounds according to local viticulture guidance.",
        "advisory": "Inspect the trunk and cordons as well as leaves. Consult a viticulture specialist for confirmation."
    },
    "leaf blight": {
        "type": "Fungal disease",
        "symptoms": "Brown or dark irregular leaf lesions that may enlarge and cause leaf drying.",
        "causes": "The PlantVillage grape label refers to Isariopsis leaf spot, associated with Pseudocercospora vitis.",
        "treatment": "Remove affected debris where practical, improve canopy airflow and avoid prolonged leaf wetness.",
        "medicines": "Use only a fungicide registered for grape leaf blight/Isariopsis leaf spot and recommended locally.",
        "prevention": "Maintain vineyard sanitation, suitable canopy management and regular scouting.",
        "advisory": "Because several grape leaf diseases look similar, confirm the pathogen before selecting a fungicide."
    },
    "citrus greening": {
        "type": "Bacterial disease (Huanglongbing / HLB)",
        "symptoms": "Blotchy, asymmetric yellow leaf mottling, uneven fruit coloring, small or misshapen fruit and branch decline.",
        "causes": "Associated with Candidatus Liberibacter bacteria and spread by citrus psyllids.",
        "treatment": "Arrange expert confirmation and follow official local guidance for infected trees and psyllid management.",
        "medicines": "There is no curative medicine that eliminates HLB from an infected tree. Vector-control products must be officially recommended and registered.",
        "prevention": "Use certified disease-free nursery plants, monitor psyllids and follow area-level citrus disease management guidance.",
        "advisory": "Contact the local horticulture department or KVK promptly. Do not remove a tree based only on this AI prediction."
    },
    "bacterial spot": {
        "type": "Bacterial disease",
        "symptoms": "Small dark, sometimes water-soaked or angular spots; yellow halos may occur and severe infections can cause defoliation.",
        "causes": "Bacterial pathogens; the species differs among peach, pepper and tomato.",
        "treatment": "Use disease-free seed or seedlings, avoid handling wet plants, sanitize tools and remove badly affected debris where appropriate.",
        "medicines": "Copper-based bactericides may be considered only where registered for the exact crop and disease. Copper products are preventive/suppressive, not a guaranteed cure; resistance and crop injury are possible.",
        "prevention": "Use clean planting material, rotate crops where suitable, avoid overhead irrigation and sanitize equipment.",
        "advisory": "Do not assume a fungicide will cure a bacterial disease. Confirm the crop-specific pathogen with an agricultural officer."
    },
    "early blight": {
        "type": "Fungal disease",
        "symptoms": "Brown leaf spots with concentric, target-like rings, often beginning on older leaves; yellowing and leaf drop may follow.",
        "causes": "Commonly associated with Alternaria solani in potato and tomato.",
        "treatment": "Remove infected lower leaves where practical, rotate crops, manage crop debris and avoid prolonged leaf wetness.",
        "medicines": "Mancozeb, chlorothalonil or other protectant fungicides are used in some jurisdictions for early blight, but use in India must be checked against current CIBRC registration and the exact crop label. Do not copy a dose from another crop or formulation.",
        "prevention": "Use healthy seed tubers or seedlings, crop rotation, balanced nutrition and field sanitation.",
        "advisory": "Look for concentric rings and compare with Septoria and target spot. Ask the local KVK for a currently approved product and spray interval."
    },
    "late blight": {
        "type": "Oomycete disease",
        "symptoms": "Water-soaked dark lesions that spread rapidly; in humid conditions a pale or whitish growth may appear on leaf undersides.",
        "causes": "Caused by Phytophthora infestans and favored by cool, humid weather.",
        "treatment": "Remove badly infected material where appropriate, avoid prolonged leaf wetness and monitor the field frequently.",
        "medicines": "Late blight requires products specifically labelled for Phytophthora infestans. Copper products or oomycete-targeting fungicides may be recommended depending on crop and local registration; confirm with KVK and the current label.",
        "prevention": "Use healthy seed tubers or seedlings, suitable spacing, crop sanitation and regular scouting.",
        "advisory": "Late blight can spread quickly. Seek same-day local agricultural advice; do not use an early-blight product automatically."
    },
    "leaf mold": {
        "type": "Fungal disease",
        "symptoms": "Pale yellow patches on upper leaf surfaces and olive-green to gray fungal growth underneath, especially in humid conditions.",
        "causes": "Caused by Passalora fulva and favored by high humidity and poor ventilation.",
        "treatment": "Improve ventilation, reduce excess humidity and remove severely affected leaves where practical.",
        "medicines": "Use only a fungicide registered for tomato leaf mold and recommended by a local plant-protection specialist.",
        "prevention": "Provide adequate plant spacing, ventilate protected cultivation and avoid excess moisture.",
        "advisory": "Inspect the underside of tomato leaves and confirm the diagnosis before spraying."
    },
    "septoria leaf spot": {
        "type": "Fungal disease",
        "symptoms": "Small circular spots with pale or gray centers, dark margins and sometimes tiny black dots.",
        "causes": "Caused by Septoria lycopersici and spread through infected debris and water splash.",
        "treatment": "Remove infected lower leaves and manage crop residues; avoid wetting foliage when possible.",
        "medicines": "A tomato leaf-spot fungicide may be considered only if registered for this disease and crop in India and recommended locally.",
        "prevention": "Practice crop rotation, field sanitation, clean tools and suitable plant spacing.",
        "advisory": "Compare the small spots with early blight and target spot before choosing treatment."
    },
    "spider mites": {
        "type": "Mite infestation (not a fungal disease)",
        "symptoms": "Fine pale speckling, bronzing, leaf drying and sometimes fine webbing, often visible on leaf undersides.",
        "causes": "Feeding by spider mites; hot, dry and dusty conditions can favor outbreaks.",
        "treatment": "Inspect leaf undersides with a hand lens, conserve beneficial predators and remove heavily infested leaves where practical.",
        "medicines": "If confirmed, use a miticide specifically registered for the crop and mite in India. Ordinary fungicides do not control mites; avoid unnecessary broad-spectrum insecticides.",
        "prevention": "Monitor leaf undersides, reduce dust and avoid unnecessary pesticide applications that harm natural enemies.",
        "advisory": "Confirm moving mites or eggs with a magnifier before using a miticide."
    },
    "target spot": {
        "type": "Fungal disease",
        "symptoms": "Brown circular leaf spots, often with concentric rings; lesions can merge and cause leaf drop.",
        "causes": "Associated with Corynespora cassiicola.",
        "treatment": "Remove infected debris where practical, improve airflow and avoid prolonged leaf wetness.",
        "medicines": "Use only a fungicide registered for tomato target spot and recommended by a local agricultural specialist.",
        "prevention": "Practice crop rotation, field sanitation and regular monitoring.",
        "advisory": "Target spot can resemble early blight. Confirm the disease before choosing a product."
    },
    "yellow leaf curl virus": {
        "type": "Viral disease",
        "symptoms": "Upward leaf curling, yellowing, smaller leaves, shortened internodes and stunted plant growth.",
        "causes": "Tomato yellow leaf curl virus, commonly transmitted by whiteflies.",
        "treatment": "Remove infected plants only when advised, manage whiteflies and use locally recommended resistant varieties.",
        "medicines": "There is no curative pesticide for the virus. Whitefly-control products manage the vector, not the virus, and must be registered for tomato.",
        "prevention": "Use healthy seedlings, resistant varieties where available, insect-proof nursery practices and whitefly monitoring.",
        "advisory": "Manage the whitefly vector and seek local confirmation. Do not describe insecticide as a cure for a virus."
    },
    "tomato mosaic virus": {
        "type": "Viral disease",
        "symptoms": "Mosaic light- and dark-green leaf patterns, leaf distortion and sometimes stunted growth.",
        "causes": "Tomato mosaic virus can spread through infected plant material, contaminated hands and tools.",
        "treatment": "Remove infected plants where recommended and clean tools and hands after handling suspect plants.",
        "medicines": "No curative pesticide or fungicide is available for the virus.",
        "prevention": "Use healthy seed, resistant varieties where available, sanitize tools and avoid handling healthy plants after infected plants.",
        "advisory": "Isolate suspicious plants and obtain expert confirmation before removing valuable crops."
    },
    "leaf scorch": {
        "type": "Leaf disease (cause requires confirmation)",
        "symptoms": "Leaf-edge browning, reddish or purple discoloration and drying or scorched-looking patches.",
        "causes": "The PlantVillage strawberry label is associated with leaf scorch caused by Diplocarpon earlianum; other stresses can look similar.",
        "treatment": "Remove infected old leaves where practical, improve field sanitation and avoid prolonged leaf wetness.",
        "medicines": "Use only a fungicide registered for strawberry leaf scorch and recommended locally. No universal medicine or dose is appropriate.",
        "prevention": "Use healthy runners, maintain spacing, remove infected debris and monitor new leaves.",
        "advisory": "Check for other causes of leaf-edge burn, including water or nutrient stress, before spraying."
    }
}


def normalize_label(value):
    return " ".join(
        str(value).lower()
        .replace("___", " ")
        .replace("_", " ")
        .replace("-", " ")
        .replace(",", " ")
        .replace("(", " ")
        .replace(")", " ")
        .split()
    )


def get_disease_advisory(raw_prediction):
    parts = str(raw_prediction).split("___", 1)

    crop = parts[0].replace("_", " ").replace(",", " ").strip()

    disease = (
        parts[1].replace("_", " ").strip()
        if len(parts) > 1
        else "Unknown"
    )

    normalized = normalize_label(raw_prediction)

    if (
        "haunglongbing" in normalized
        or "huanglongbing" in normalized
        or "citrus greening" in normalized
    ):
        key = "citrus greening"
    elif "healthy" in normalized:
        key = "healthy"
    elif "yellow leaf curl" in normalized:
        key = "yellow leaf curl virus"
    elif "mosaic virus" in normalized:
        key = "tomato mosaic virus"
    elif "spider mites" in normalized or "two spotted spider mite" in normalized:
        key = "spider mites"
    elif "septoria" in normalized:
        key = "septoria leaf spot"
    elif "northern leaf blight" in normalized:
        key = "northern leaf blight"
    elif "gray leaf spot" in normalized or "cercospora" in normalized:
        key = "gray leaf spot"
    elif "common rust" in normalized:
        key = "common rust"
    elif "cedar apple rust" in normalized:
        key = "cedar apple rust"
    elif "powdery mildew" in normalized:
        key = "powdery mildew"
    elif "bacterial spot" in normalized:
        key = "bacterial spot"
    elif "early blight" in normalized:
        key = "early blight"
    elif "late blight" in normalized:
        key = "late blight"
    elif "leaf mold" in normalized:
        key = "leaf mold"
    elif "target spot" in normalized:
        key = "target spot"
    elif "leaf scorch" in normalized:
        key = "leaf scorch"
    elif "esca" in normalized or "black measles" in normalized:
        key = "esca"
    elif "isariopsis" in normalized or "leaf blight" in normalized:
        key = "leaf blight"
    elif "black rot" in normalized:
        key = "black rot"
    elif "apple scab" in normalized:
        key = "apple scab"
    else:
        key = None

    info = DISEASE_GUIDES.get(key)

    if info is None:
        info = {
            "type": "Requires expert identification",
            "symptoms": "The model selected this class, but visible symptoms must be checked on the plant.",
            "causes": "The exact cause cannot be confirmed from an image classification alone.",
            "treatment": "Inspect the crop and seek a confirmed diagnosis before treatment.",
            "medicines": "No medicine recommendation is available until the disease and crop are confirmed.",
            "prevention": "Use healthy planting material, maintain field hygiene and monitor the crop regularly.",
            "advisory": "Contact your local Krishi Vigyan Kendra (KVK) or agricultural officer for crop-specific advice."
        }

    result = {
        "crop": crop,
        "disease": disease,
        **info
    }

    language = session.get("language", "en")

    if language == "hi":
        translations = load_translations("hi")

        disease_guides = translations.get("disease_guides", {})
        guide_key = key if key else "unknown"

        hindi_guide = (
            disease_guides.get(guide_key, {})
            if isinstance(disease_guides, dict)
            else {}
        )

        if isinstance(hindi_guide, dict):
            for field in (
                "type", "symptoms", "causes",
                "treatment", "medicines",
                "prevention", "advisory"
            ):
                if hindi_guide.get(field):
                    result[field] = hindi_guide[field]

        crop_names = translations.get("crop_names", {})
        disease_names = translations.get("disease_names", {})

        if isinstance(crop_names, dict):
            result["crop"] = crop_names.get(
                normalize_label(crop),
                crop
            )

        if isinstance(disease_names, dict):
            result["disease"] = disease_names.get(
                normalize_label(disease),
                disease
            )

    return result


# =====================================================
# 5. DATABASE CONNECTION AND INITIALIZATION
# =====================================================

@contextmanager
def db():
    """Open a database connection and always close it."""

    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")

    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db():
    with db() as con:

        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'farmer',
                is_active INTEGER NOT NULL DEFAULT 1
            )
        """)

        columns = {
            row["name"]
            for row in con.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        }

        if "role" not in columns:
            con.execute("""
                ALTER TABLE users
                ADD COLUMN role TEXT NOT NULL DEFAULT 'farmer'
            """)

        if "is_active" not in columns:
            con.execute("""
                ALTER TABLE users
                ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1
            """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_scans_user
            ON scans(user_id)
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                message TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_user
            ON chat_messages(user_id, id)
        """)


# =====================================================
# 6. LOGIN AND ADMIN ACCESS PROTECTION
# =====================================================

def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        if session.get("role") != "farmer":
            if session.get("role") == "admin":
                return redirect(url_for("admin_dashboard"))

            clear_session_preserving_language()
            return redirect(url_for("login"))

        with db() as con:
            user = con.execute("""
                SELECT is_active, role
                FROM users
                WHERE id = ?
            """, (session["user_id"],)).fetchone()

        if not user or user["role"] != "farmer":
            clear_session_preserving_language()
            return redirect(url_for("login"))

        if not user["is_active"]:
            clear_session_preserving_language()
            flash(tr("account_inactive"), "error")
            return redirect(url_for("login"))

        return fn(*args, **kwargs)

    return wrapped


def admin_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("admin_login"))

        if session.get("role") != "admin":
            if session.get("role") == "farmer":
                return redirect(url_for("dashboard"))

            clear_session_preserving_language()
            return redirect(url_for("admin_login"))

        with db() as con:
            admin = con.execute("""
                SELECT role, is_active
                FROM users
                WHERE id = ?
            """, (session["user_id"],)).fetchone()

        if (
            not admin
            or admin["role"] != "admin"
            or not admin["is_active"]
        ):
            clear_session_preserving_language()
            flash(tr("admin_access_required"), "error")
            return redirect(url_for("admin_login"))

        return fn(*args, **kwargs)

    return wrapped


# =====================================================
# 7. LOAD AI MODEL
# =====================================================

def load_ai():
    global _model, _class_names

    if _model is not None:
        return _model

    try:
        import tensorflow as tf

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        if not os.path.exists(CLASS_FILE):
            raise FileNotFoundError(
                f"Class names not found: {CLASS_FILE}"
            )

        loaded_model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        with open(CLASS_FILE, encoding="utf-8") as file:
            class_names = [
                line.strip()
                for line in file
                if line.strip()
            ]

        if isinstance(loaded_model.output_shape, list):
            raise ValueError(
                "This app expects one classification output."
            )

        output_classes = loaded_model.output_shape[-1]

        if len(class_names) != output_classes:
            raise ValueError(
                f"Model has {output_classes} outputs but class file "
                f"has {len(class_names)} labels. Check the exact "
                f"class order used during training."
            )

        if len(class_names) != 38:
            raise ValueError(
                f"Expected 38 classes, found {len(class_names)}."
            )

        _model = loaded_model
        _class_names = class_names

        app.logger.info(
            "CropCare AI model loaded with %s classes.",
            len(_class_names)
        )

        return _model

    except Exception as error:
        _model = None
        _class_names = None

        app.logger.exception("AI model loading failed.")

        raise RuntimeError(
            "AI model could not be loaded. Check your model files and TensorFlow installation."
        ) from error


# =====================================================
# 8. CROP DISEASE PREDICTION
# =====================================================

def load_crop_recommendation_model():
    global _crop_recommendation_model
    global _recommended_crop_names

    if _crop_recommendation_model is not None:
        return _crop_recommendation_model

    try:
        import joblib

        if not os.path.exists(CROP_RECOMMENDATION_MODEL_PATH):
            raise FileNotFoundError(
                f"Crop recommendation model not found: "
                f"{CROP_RECOMMENDATION_MODEL_PATH}"
            )

        if not os.path.exists(CROP_NAMES_PATH):
            raise FileNotFoundError(
                f"Crop names file not found: {CROP_NAMES_PATH}"
            )

        model = joblib.load(CROP_RECOMMENDATION_MODEL_PATH)

        with open(CROP_NAMES_PATH, "r", encoding="utf-8") as file:
            crop_names = [
                line.strip()
                for line in file
                if line.strip()
            ]

        if not crop_names:
            raise ValueError("Crop names file is empty.")

        if hasattr(model, "classes_"):
            model_classes = {
                str(item).strip().lower()
                for item in model.classes_
            }
            file_classes = {
                str(item).strip().lower()
                for item in crop_names
            }

            if model_classes != file_classes:
                raise ValueError(
                    "Crop names do not match the model classes."
                )

        _crop_recommendation_model = model
        _recommended_crop_names = crop_names

        app.logger.info(
            "Crop recommendation model loaded successfully."
        )

        return _crop_recommendation_model

    except Exception as error:
        app.logger.exception(
            "Crop recommendation model loading failed."
        )
        raise RuntimeError(
            "Could not load the crop recommendation model. "
            "Check the model files and joblib installation."
        ) from error


def predict_image(path):
    model = load_ai()

    try:
        with Image.open(path) as original:
            img = original.convert("RGB")
            img = img.resize((224, 224))

        arr = np.asarray(img, dtype=np.float32)

        # Preprocessing is already included in your trained model.
        # Do not apply MobileNetV2 preprocessing a second time.

        predictions = model.predict(
            np.expand_dims(arr, axis=0),
            verbose=0
        )[0]

        if len(predictions) != len(_class_names):
            raise ValueError("Prediction class count mismatch.")

        if not np.all(np.isfinite(predictions)):
            raise ValueError("Invalid prediction values.")

        if np.any(predictions < 0) or np.any(predictions > 1):
            raise ValueError("Invalid probability values.")

        if not np.isclose(np.sum(predictions), 1.0, atol=0.02):
            raise ValueError(
                "Model output is not a valid probability distribution."
            )

        top_indices = np.argsort(predictions)[::-1][:3]

        best_index = int(top_indices[0])
        prediction = _class_names[best_index]
        confidence = float(predictions[best_index]) * 100

        alternatives = [
            {
                "name": _class_names[int(index)],
                "confidence": round(
                    float(predictions[int(index)]) * 100,
                    1
                )
            }
            for index in top_indices
        ]

        return prediction, confidence, alternatives

    except Exception:
        app.logger.exception("Image prediction failed.")
        raise


# =====================================================
# 9. HOME PAGE
# =====================================================

@app.route("/")
def home():

    if "user_id" in session:

        if session.get("role") == "admin":
            return redirect(url_for("admin_dashboard"))

        if session.get("role") == "farmer":
            return redirect(url_for("dashboard"))

        clear_session_preserving_language()

    return render_template("index.html")


# =====================================================
# 10. FARMER REGISTRATION
# =====================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or len(password) < 8:
            flash(tr("registration_required"), "error")

        else:
            try:
                with db() as con:
                    cur = con.execute("""
                        INSERT INTO users
                        (name, email, password, created_at)
                        VALUES (?, ?, ?, ?)
                    """, (
                        name,
                        email,
                        generate_password_hash(password),
                        datetime.now().isoformat(timespec="seconds")
                    ))

                    user_id = cur.lastrowid

                clear_session_preserving_language()

                session["user_id"] = user_id
                session["name"] = name
                session["role"] = "farmer"

                return redirect(url_for("dashboard"))

            except sqlite3.IntegrityError:
                flash(tr("email_exists"), "error")

    return render_template("auth.html", mode="register")


# =====================================================
# 11. FARMER LOGIN
# =====================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").lower().strip()
        password = request.form.get("password", "")

        with db() as con:
            user = con.execute("""
                SELECT *
                FROM users
                WHERE email = ?
            """, (email,)).fetchone()

        if user and check_password_hash(user["password"], password):

            if not user["is_active"]:
                flash(tr("account_inactive"), "error")
                return render_template("auth.html", mode="login")

            if user["role"] != "farmer":
                flash(tr("use_admin_login"), "error")
                return render_template("auth.html", mode="login")

            clear_session_preserving_language()

            session["user_id"] = user["id"]
            session["name"] = user["name"]
            session["role"] = "farmer"

            return redirect(url_for("dashboard"))

        flash(tr("incorrect_credentials"), "error")

    return render_template("auth.html", mode="login")


# =====================================================
# 12. FARMER LOGOUT
# =====================================================

@app.route("/logout", methods=["GET", "POST"])
def logout():
    clear_session_preserving_language()
    return redirect(url_for("home"))


# =====================================================
# 13. FARMER DASHBOARD
# =====================================================

@app.route("/dashboard")
@login_required
def dashboard():

    with db() as con:

        scans = con.execute("""
            SELECT *
            FROM scans
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 5
        """, (session["user_id"],)).fetchall()

        total = con.execute("""
            SELECT COUNT(*)
            FROM scans
            WHERE user_id = ?
        """, (session["user_id"],)).fetchone()[0]

        healthy = con.execute("""
            SELECT COUNT(*)
            FROM scans
            WHERE user_id = ?
            AND lower(prediction) LIKE '%healthy%'
        """, (session["user_id"],)).fetchone()[0]

    return render_template(
        "dashboard.html",
        scans=scans,
        total=total,
        healthy=healthy
    )


# =====================================================
# 14. CROP DISEASE DETECTION
# =====================================================

@app.route("/detect", methods=["GET", "POST"])
@login_required
def detect():

    result = None

    if request.method == "POST":

        file = request.files.get("leaf_image")

        if not file or not file.filename:
            flash(tr("select_leaf_image"), "error")

        elif (
            "." not in file.filename
            or file.filename.rsplit(".", 1)[1].lower() not in ALLOWED
        ):
            flash(tr("invalid_image_type"), "error")

        else:

            original_name = secure_filename(file.filename)

            if not original_name:
                flash(tr("invalid_filename"), "error")
                return render_template("detect.html", result=None)

            filename = f"{uuid.uuid4()}_{original_name}"

            path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            try:
                file.save(path)

                if os.path.getsize(path) == 0:
                    raise ValueError("Uploaded file is empty.")

                with Image.open(path) as image_file:
                    if image_file.format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError("Unsupported image format.")

                    image_file.verify()

                prediction, confidence, alternatives = predict_image(path)

                advisory = get_disease_advisory(prediction)

                with db() as con:
                    con.execute("""
                        INSERT INTO scans
                        (
                            user_id,
                            filename,
                            prediction,
                            confidence,
                            created_at
                        )
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        session["user_id"],
                        filename,
                        prediction,
                        confidence,
                        datetime.now().isoformat(timespec="seconds")
                    ))

                alternative_results = []

                for item in alternatives:

                    alternative_name = item["name"]

                    if session.get("language") == "hi":
                        alternative_advisory = get_disease_advisory(
                            alternative_name
                        )

                        alternative_name = (
                            alternative_advisory["crop"]
                            + " - "
                            + alternative_advisory["disease"]
                        )

                    alternative_results.append({
                        "name": alternative_name,
                        "confidence": item["confidence"]
                    })

                low_confidence = confidence < 60

                advice = advisory["advisory"]

                if low_confidence:
                    advice = tr("low_confidence") + " " + advice

                result = {
                    "prediction": (
                        advisory["crop"]
                        + " - "
                        + advisory["disease"]
                    ),
                    "raw_prediction": prediction,
                    "crop": advisory["crop"],
                    "disease": advisory["disease"],
                    "disease_type": advisory["type"],
                    "confidence": round(confidence, 1),
                    "alternatives": alternative_results,
                    "low_confidence": low_confidence,
                    "symptoms": advisory["symptoms"],
                    "causes": advisory["causes"],
                    "treatment": advisory["treatment"],
                    "medicines": advisory["medicines"],
                    "prevention": advisory["prevention"],
                    "advice": advice,
                    "filename": filename
                }

            except RuntimeError as error:

                if os.path.exists(path):
                    os.remove(path)

                app.logger.error("Detection runtime error: %s", error)
                flash(str(error), "error")

            except (
                ValueError,
                UnidentifiedImageError,
                OSError
            ):

                if os.path.exists(path):
                    os.remove(path)

                flash(tr("image_processing_error"), "error")

            except Exception:

                if os.path.exists(path):
                    os.remove(path)

                app.logger.exception("Image detection error.")
                flash(tr("image_processing_error"), "error")

    return render_template("detect.html", result=result)


# =====================================================
# 15. FARMER DETECTION HISTORY
# =====================================================

@app.route("/history")
@login_required
def history():

    with db() as con:
        scans = con.execute("""
            SELECT *
            FROM scans
            WHERE user_id = ?
            ORDER BY id DESC
        """, (session["user_id"],)).fetchall()

    return render_template("history.html", scans=scans)

# =====================================================
# 16. ADVANCED CROP DISEASE ANALYTICS
# =====================================================

def get_analytics_data(user_id=None):

    with db() as con:

        if user_id is not None:
            where_clause = "WHERE scans.user_id = ?"
            params = (user_id,)
        else:
            where_clause = ""
            params = ()

        # -------------------------------------------------
        # TOTAL SCANS
        # -------------------------------------------------

        total_scans = con.execute(
            f"SELECT COUNT(*) FROM scans {where_clause}",
            params
        ).fetchone()[0]

        # -------------------------------------------------
        # HEALTHY SCANS
        # -------------------------------------------------

        healthy_condition = "LOWER(TRIM(scans.prediction)) LIKE '%healthy%'"

        healthy_query = f"""
            SELECT COUNT(*)
            FROM scans
            {where_clause}
            {"AND" if where_clause else "WHERE"}
            {healthy_condition}
        """

        healthy_scans = con.execute(
            healthy_query, params
        ).fetchone()[0]

        diseased_scans = total_scans - healthy_scans

        # -------------------------------------------------
        # AVERAGE CONFIDENCE
        # -------------------------------------------------

        average_confidence = con.execute(
            f"""
            SELECT AVG(scans.confidence)
            FROM scans
            {where_clause}
            """,
            params
        ).fetchone()[0]

        # -------------------------------------------------
        # DISEASE DISTRIBUTION
        # Healthy predictions are excluded.
        # -------------------------------------------------

        disease_rows = con.execute(
            f"""
            SELECT
                scans.prediction,
                COUNT(*) AS total
            FROM scans
            {where_clause}
            {"AND" if where_clause else "WHERE"}
            LOWER(TRIM(scans.prediction)) NOT LIKE '%healthy%'
            GROUP BY scans.prediction
            ORDER BY total DESC, scans.prediction ASC
            LIMIT 15
            """,
            params
        ).fetchall()

        # -------------------------------------------------
        # MONTHLY ACTIVITY
        # -------------------------------------------------

        monthly_rows = con.execute(
            f"""
            SELECT
                substr(scans.created_at, 1, 7) AS month,
                COUNT(*) AS total
            FROM scans
            {where_clause}
            GROUP BY substr(scans.created_at, 1, 7)
            ORDER BY month ASC
            """,
            params
        ).fetchall()

        # -------------------------------------------------
        # DAILY ACTIVITY - LAST 7 DAYS
        # -------------------------------------------------

        today = datetime.now().date()
        first_day = today.fromordinal(today.toordinal() - 6)

        daily_rows = con.execute(
            f"""
            SELECT
                substr(scans.created_at, 1, 10) AS scan_date,
                COUNT(*) AS total
            FROM scans
            {where_clause}
            {"AND" if where_clause else "WHERE"}
            substr(scans.created_at, 1, 10) >= ?
            GROUP BY substr(scans.created_at, 1, 10)
            ORDER BY scan_date ASC
            """,
            params + (first_day.isoformat(),)
        ).fetchall()

        daily_lookup = {
            row["scan_date"]: row["total"]
            for row in daily_rows
        }

        daily_labels = []
        daily_values = []

        for offset in range(7):
            day = first_day.fromordinal(
                first_day.toordinal() + offset
            )
            day_text = day.isoformat()

            daily_labels.append(day_text)
            daily_values.append(
                daily_lookup.get(day_text, 0)
            )

        # -------------------------------------------------
        # CROP-WISE DISTRIBUTION
        # Crop name is taken from PlantVillage label.
        # Example: Tomato___Early_blight -> Tomato
        # -------------------------------------------------

        crop_rows = con.execute(
            f"""
            SELECT
                CASE
                    WHEN instr(scans.prediction, '___') > 0
                    THEN substr(
                        scans.prediction,
                        1,
                        instr(scans.prediction, '___') - 1
                    )
                    ELSE 'Unknown'
                END AS crop_name,
                COUNT(*) AS total
            FROM scans
            {where_clause}
            GROUP BY crop_name
            ORDER BY total DESC, crop_name ASC
            LIMIT 10
            """,
            params
        ).fetchall()

        # -------------------------------------------------
        # RECENT SCANS
        # -------------------------------------------------

        recent_scans = con.execute(
            f"""
            SELECT
                scans.id,
                scans.user_id,
                scans.filename,
                scans.prediction,
                scans.confidence,
                scans.created_at
            FROM scans
            {where_clause}
            ORDER BY scans.id DESC
            LIMIT 10
            """,
            params
        ).fetchall()

        # -------------------------------------------------
        # TOP FARMERS - ADMIN ONLY
        # -------------------------------------------------

        top_farmers = []

        if user_id is None:

            top_farmers = con.execute("""
                SELECT
                    users.id AS farmer_id,
                    users.name AS farmer_name,
                    users.email AS farmer_email,
                    COUNT(scans.id) AS total_scans
                FROM users
                LEFT JOIN scans
                    ON users.id = scans.user_id
                WHERE users.role = 'farmer'
                GROUP BY
                    users.id,
                    users.name,
                    users.email
                ORDER BY total_scans DESC, users.name ASC
                LIMIT 10
            """).fetchall()

        # -------------------------------------------------
        # PREPARE TEMPLATE DATA
        # -------------------------------------------------

        result = {
            "total_scans": total_scans,
            "healthy_scans": healthy_scans,
            "diseased_scans": diseased_scans,

            "average_confidence": round(
                float(average_confidence or 0), 1
            ),

            "disease_labels": [
                row["prediction"] for row in disease_rows
            ],

            "disease_values": [
                row["total"] for row in disease_rows
            ],

            "monthly_labels": [
                row["month"] for row in monthly_rows
            ],

            "monthly_values": [
                row["total"] for row in monthly_rows
            ],

            "daily_labels": daily_labels,
            "daily_values": daily_values,

            "crop_labels": [
                row["crop_name"] for row in crop_rows
            ],

            "crop_values": [
                row["total"] for row in crop_rows
            ],

            "recent_scans": recent_scans,
            "top_farmers": top_farmers
        }

    app.logger.info(
        "Analytics generated: user_id=%s, total=%s, "
        "healthy=%s, diseased=%s",
        user_id,
        result["total_scans"],
        result["healthy_scans"],
        result["diseased_scans"]
    )

    return result


# =====================================================
# 17. FARMER ANALYTICS DASHBOARD
# =====================================================

@app.route("/analytics")
@login_required
def analytics():

    data = get_analytics_data(
        user_id=session["user_id"]
    )

    return render_template(
        "analytics.html",
        data=data,
        is_admin=False
    )


# =====================================================
# 18. ADMIN ANALYTICS DASHBOARD
# =====================================================

@app.route("/admin/analytics")
@admin_required
def admin_analytics():

    data = get_analytics_data()

    return render_template(
        "analytics.html",
        data=data,
        is_admin=True
    )


# =====================================================
# 19. ADVANCED ANALYTICS PDF GENERATOR
# =====================================================

def generate_analytics_pdf(user_id=None):

    from io import BytesIO
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        PageBreak
    )

    data = get_analytics_data(user_id=user_id)

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=32,
        leftMargin=32,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CropCareTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#176b45"),
        alignment=TA_CENTER,
        fontSize=21,
        spaceAfter=8
    )

    heading_style = ParagraphStyle(
        "CropCareHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#183b56"),
        fontSize=13,
        spaceBefore=15,
        spaceAfter=8
    )

    cell_style = ParagraphStyle(
        "CropCareCell",
        parent=styles["BodyText"],
        fontSize=8,
        leading=10
    )

    elements = []

    def make_table(rows, widths):

        table = Table(
            rows,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT"
        )

        table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#176b45")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.HexColor("#cbd5dc")
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#f3f7f5")
                    ]
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE"
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                )
            ])
        )

        return table

    def safe_cell(value):
        return Paragraph(
            escape(str(value if value is not None else "-")),
            cell_style
        )

    # -------------------------------------------------
    # REPORT HEADER
    # -------------------------------------------------

    elements.append(
        Paragraph("CropCare AI", title_style)
    )

    elements.append(
        Paragraph(
            "Advanced Crop Analytics Report",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            "Generated: " + datetime.now().strftime(
                "%d-%m-%Y %H:%M"
            ),
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 18))

    # -------------------------------------------------
    # SUMMARY
    # -------------------------------------------------

    elements.append(
        Paragraph("Analytics Overview", heading_style)
    )

    summary_rows = [
        ["Metric", "Result"],
        ["Total Scans", str(data["total_scans"])],
        ["Healthy Scans", str(data["healthy_scans"])],
        ["Diseased Scans", str(data["diseased_scans"])],
        [
            "Average Confidence",
            str(data["average_confidence"]) + "%"
        ]
    ]

    elements.append(
        make_table(summary_rows, [300, 180])
    )

    # -------------------------------------------------
    # DISEASE DISTRIBUTION
    # -------------------------------------------------

    elements.append(
        Paragraph("Disease Distribution", heading_style)
    )

    disease_rows = [
        ["Disease Name", "Number of Scans"]
    ]

    for label, value in zip(
        data["disease_labels"],
        data["disease_values"]
    ):
        disease_rows.append([
            safe_cell(
                str(label).replace("___", " - ").replace("_", " ")
            ),
            str(value)
        ])

    if len(disease_rows) == 1:
        disease_rows.append([
            "No disease records available",
            "0"
        ])

    elements.append(
        make_table(disease_rows, [300, 180])
    )

    # -------------------------------------------------
    # CROP-WISE DISTRIBUTION
    # -------------------------------------------------

    elements.append(
        Paragraph("Crop-wise Analysis", heading_style)
    )

    crop_rows = [
        ["Crop Name", "Number of Scans"]
    ]

    for label, value in zip(
        data["crop_labels"],
        data["crop_values"]
    ):
        crop_rows.append([
            safe_cell(label),
            str(value)
        ])

    if len(crop_rows) == 1:
        crop_rows.append([
            "No crop records available",
            "0"
        ])

    elements.append(
        make_table(crop_rows, [300, 180])
    )

    # -------------------------------------------------
    # MONTHLY ACTIVITY
    # -------------------------------------------------

    elements.append(
        Paragraph("Monthly Detection Activity", heading_style)
    )

    monthly_rows = [
        ["Month", "Total Scans"]
    ]

    for month, total in zip(
        data["monthly_labels"],
        data["monthly_values"]
    ):
        monthly_rows.append([
            str(month),
            str(total)
        ])

    if len(monthly_rows) == 1:
        monthly_rows.append([
            "No monthly records available",
            "0"
        ])

    elements.append(
        make_table(monthly_rows, [300, 180])
    )

    # -------------------------------------------------
    # DAILY ACTIVITY
    # -------------------------------------------------

    elements.append(
        Paragraph("Last 7 Days Activity", heading_style)
    )

    daily_rows = [
        ["Date", "Total Scans"]
    ]

    for day, total in zip(
        data["daily_labels"],
        data["daily_values"]
    ):
        daily_rows.append([
            str(day),
            str(total)
        ])

    elements.append(
        make_table(daily_rows, [300, 180])
    )

    # -------------------------------------------------
    # ADMIN TOP FARMERS
    # -------------------------------------------------

    if user_id is None:

        elements.append(
            Paragraph("Most Active Farmers", heading_style)
        )

        farmer_rows = [
            ["Farmer Name", "Email", "Total Scans"]
        ]

        
        for farmer in data["top_farmers"]:
            farmer_rows.append([
        safe_cell(farmer["farmer_name"]),
        safe_cell(farmer["farmer_email"]),
        str(farmer["total_scans"])
        ])


        if len(farmer_rows) == 1:
            farmer_rows.append([
                "No farmers available",
                "-",
                "0"
            ])

        elements.append(
            make_table(farmer_rows, [150, 230, 90])
        )

    # -------------------------------------------------
    # RECENT SCANS
    # -------------------------------------------------

    elements.append(
        Paragraph("Recent Scan Records", heading_style)
    )

    recent_rows = [
        ["Filename", "Prediction", "Confidence", "Date"]
    ]

    for scan in data["recent_scans"]:

        prediction = (
            str(scan["prediction"])
            .replace("___", " - ")
            .replace("_", " ")
        )

        recent_rows.append([
            safe_cell(scan["filename"]),
            safe_cell(prediction),
            str(round(float(scan["confidence"] or 0), 1)) + "%",
            safe_cell(scan["created_at"])
        ])

    if len(recent_rows) == 1:
        recent_rows.append([
            "No scan records",
            "-",
            "-",
            "-"
        ])

    elements.append(
        make_table(recent_rows, [100, 175, 75, 120])
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "CropCare AI - Smarter Crop Care, Healthier Harvests",
            styles["Italic"]
        )
    )

    document.build(elements)

    buffer.seek(0)

    return buffer


# =====================================================
# 20. FARMER PDF DOWNLOAD
# =====================================================

@app.route("/analytics/download")
@login_required
def download_analytics():

    try:

        buffer = generate_analytics_pdf(
            user_id=session["user_id"]
        )

        return send_file(
            buffer,
            as_attachment=True,
            download_name="CropCare_Analytics_Report.pdf",
            mimetype="application/pdf"
        )

    except Exception:

        app.logger.exception(
            "Farmer analytics PDF generation failed."
        )

        flash(
            "Unable to generate analytics report. Please try again.",
            "error"
        )

        return redirect(url_for("analytics"))


# =====================================================
# 21. ADMIN PDF DOWNLOAD
# =====================================================

@app.route("/admin/analytics/download")
@admin_required
def admin_download_analytics():

    try:

        buffer = generate_analytics_pdf()

        return send_file(
            buffer,
            as_attachment=True,
            download_name="CropCare_Admin_Analytics_Report.pdf",
            mimetype="application/pdf"
        )

    except Exception:

        app.logger.exception(
            "Admin analytics PDF generation failed."
        )

        flash(
            "Unable to generate analytics report. Please try again.",
            "error"
        )

        return redirect(url_for("admin_analytics"))



# =====================================================
# 16. ADMIN LOGIN
# =====================================================

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():

    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":

        email = request.form.get("email", "").lower().strip()
        password = request.form.get("password", "")

        with db() as con:
            admin = con.execute("""
                SELECT *
                FROM users
                WHERE email = ?
                AND role = 'admin'
                AND is_active = 1
            """, (email,)).fetchone()

        if admin and check_password_hash(admin["password"], password):

            clear_session_preserving_language()

            session["user_id"] = admin["id"]
            session["name"] = admin["name"]
            session["role"] = "admin"

            return redirect(url_for("admin_dashboard"))

        flash(tr("admin_invalid_credentials"), "error")

    return render_template("admin_login.html")


# =====================================================
# 17. ADMIN DASHBOARD
# =====================================================

@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():

    with db() as con:

        total_farmers = con.execute("""
            SELECT COUNT(*)
            FROM users
            WHERE role = 'farmer'
        """).fetchone()[0]

        active_farmers = con.execute("""
            SELECT COUNT(*)
            FROM users
            WHERE role = 'farmer'
            AND is_active = 1
        """).fetchone()[0]

        total_scans = con.execute("""
            SELECT COUNT(*)
            FROM scans
        """).fetchone()[0]

        total_healthy = con.execute("""
            SELECT COUNT(*)
            FROM scans
            WHERE lower(prediction) LIKE '%healthy%'
        """).fetchone()[0]

        total_diseased = total_scans - total_healthy

        recent_scans = con.execute("""
            SELECT
                scans.*,
                users.name AS farmer_name
            FROM scans
            JOIN users ON scans.user_id = users.id
            ORDER BY scans.id DESC
            LIMIT 10
        """).fetchall()

    return render_template(
        "admin_dashboard.html",
        total_farmers=total_farmers,
        active_farmers=active_farmers,
        total_scans=total_scans,
        total_healthy=total_healthy,
        total_diseased=total_diseased,
        recent_scans=recent_scans
    )


# =====================================================
# 18. ADMIN FARMER MANAGEMENT
# =====================================================

@app.route("/admin/farmers")
@admin_required
def admin_farmers():

    with db() as con:
        farmers = con.execute("""
            SELECT
                id,
                name,
                email,
                created_at,
                is_active
            FROM users
            WHERE role = 'farmer'
            ORDER BY id DESC
        """).fetchall()

    return render_template(
        "admin_farmers.html",
        farmers=farmers
    )


# =====================================================
# 19. ACTIVATE / DEACTIVATE FARMER
# =====================================================

@app.route(
    "/admin/farmer/<int:farmer_id>/toggle",
    methods=["POST"]
)
@admin_required
def toggle_farmer(farmer_id):

    with db() as con:

        farmer = con.execute("""
            SELECT id, is_active
            FROM users
            WHERE id = ?
            AND role = 'farmer'
        """, (farmer_id,)).fetchone()

        if farmer:

            new_status = 0 if farmer["is_active"] else 1

            con.execute("""
                UPDATE users
                SET is_active = ?
                WHERE id = ?
                AND role = 'farmer'
            """, (new_status, farmer_id))

            flash(tr("farmer_status_updated"), "success")

        else:
            flash(tr("farmer_not_found"), "error")

    return redirect(url_for("admin_farmers"))


# =====================================================
# 20. ADMIN LOGOUT
# =====================================================

@app.route("/admin/logout", methods=["GET", "POST"])
@admin_required
def admin_logout():

    clear_session_preserving_language()

    flash(tr("admin_logout_success"), "success")

    return redirect(url_for("home"))


# =====================================================
# 21. MODEL AND DATASET STATUS API
# =====================================================

@app.route("/api/status")
def status():

    return jsonify({
        "model_ready": os.path.exists(MODEL_PATH),
        "class_names_ready": os.path.exists(CLASS_FILE),
        "dataset": "PlantVillage (Kaggle)"
    })


# =====================================================
# 22. SECURE UPLOADED IMAGE ACCESS
# =====================================================

@app.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):

    with db() as con:
        scan = con.execute("""
            SELECT id
            FROM scans
            WHERE filename = ?
            AND user_id = ?
        """, (
            filename,
            session["user_id"]
        )).fetchone()

    if not scan:
        return tr("image_not_found"), 404

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# =====================================================
# 23. CHATBOT PAGE
# =====================================================

@app.route("/chatbot")
@login_required
def chatbot():
    """Display the chatbot page for logged-in farmers."""

    return render_template("chatbot.html")


# =====================================================
# 24. GROQ AI FARMER CHATBOT API
# =====================================================

@app.route("/api/chat", methods=["POST"])
@login_required
def chatbot_api():

    data = request.get_json(silent=True) or {}

    user_message = str(
        data.get("message", "")
    ).strip()

    language = session.get("language", "en")

    if not user_message:
        return jsonify({
            "success": False,
            "error": tr("chat_empty")
        }), 400

    if len(user_message) > 2000:
        return jsonify({
            "success": False,
            "error": tr("chat_too_long")
        }), 400

    if language == "hi":

        instructions = (
            "You are CropCare AI, a helpful and careful agricultural assistant "
            "for farmers in India. Always reply in simple Hindi using Devanagari. "
            "Give practical guidance about crop diseases, symptoms, prevention, "
            "irrigation, soil health, fertilizers and general farming. "
            "Use simple language that farmers can understand. "
            "Do not claim to diagnose a plant from text alone. "
            "Never invent pesticide doses or guarantee cures. "
            "For chemical products, advise farmers to verify current Indian "
            "registration and the exact crop label and consult their local "
            "Krishi Vigyan Kendra (KVK) or agricultural officer. "
            "If a question is unrelated to farming, politely explain that "
            "you mainly help with agriculture."
        )

    else:

        instructions = (
            "You are CropCare AI, a helpful and careful agricultural assistant "
            "for farmers in India. Always reply in simple, clear English. "
            "Give practical guidance about crop diseases, symptoms, prevention, "
            "irrigation, soil health, fertilizers and general farming. "
            "Use language that farmers can easily understand. "
            "Do not claim to diagnose a plant from text alone. "
            "Never invent pesticide doses or guarantee cures. "
            "For chemical products, advise farmers to verify current Indian "
            "registration and the exact crop label and consult their local "
            "Krishi Vigyan Kendra (KVK) or agricultural officer. "
            "If a question is unrelated to farming, politely explain that "
            "you mainly help with agriculture."
        )

    try:

        client = get_groq_client()

        with db() as con:
            previous_messages = con.execute("""
                SELECT role, message
                FROM chat_messages
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 10
            """, (session["user_id"],)).fetchall()

        messages = [
            {
                "role": "system",
                "content": instructions
            }
        ]

        for row in reversed(previous_messages):
            messages.append({
                "role": row["role"],
                "content": row["message"]
            })

        messages.append({
            "role": "user",
            "content": user_message
        })

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_completion_tokens=500
        )

        answer = (
            response.choices[0].message.content or ""
        ).strip()

        if not answer:
            raise RuntimeError("The AI service returned an empty response.")

        now = datetime.now().isoformat(timespec="seconds")

        with db() as con:

            con.execute("""
                INSERT INTO chat_messages
                (user_id, role, message, created_at)
                VALUES (?, 'user', ?, ?)
            """, (
                session["user_id"],
                user_message,
                now
            ))

            con.execute("""
                INSERT INTO chat_messages
                (user_id, role, message, created_at)
                VALUES (?, 'assistant', ?, ?)
            """, (
                session["user_id"],
                answer,
                now
            ))

        return jsonify({
            "success": True,
            "reply": answer
        }), 200

    except RuntimeError:

        app.logger.exception("Chatbot configuration error.")

        return jsonify({
            "success": False,
            "error": tr("chat_config_error")
        }), 503

    except Exception:

        app.logger.exception("Groq chatbot request failed.")

        return jsonify({
            "success": False,
            "error": tr("chat_error")
        }), 502


# =====================================================
# 25. WEATHER FORECAST MODULE
# =====================================================

@app.route("/weather", methods=["GET", "POST"])
def weather():

    weather_data = None
    city = ""

    if request.method == "POST":

        city = request.form.get("city", "").strip()

        if not city:

            weather_data = {
                "error": tr("enter_city")
            }

        else:

            try:

                weather_data = get_weather(city)

                if not weather_data:
                    weather_data = {
                        "error": tr("weather_unavailable")
                    }

            except Exception:

                app.logger.exception("Weather service error.")

                weather_data = {
                    "error": tr("weather_error")
                }

    return render_template(
        "weather.html",
        weather_data=weather_data,
        city=city
    )


# =====================================================
# 26. FILE SIZE ERROR HANDLER
# =====================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(tr("image_too_large"), "error")

    return redirect(url_for("detect"))


# =====================================================
# 27. INITIALIZE DATABASE
# =====================================================

init_db()


# =====================================================
# 28. RUN CROPCARE AI WEBSITE
# =====================================================

if __name__ == "__main__":

    print("\n================================")
    print("       CROPCARE AI WEBSITE")
    print("================================")

    print("Home:         http://127.0.0.1:5000/")
    print("Farmer Login: http://127.0.0.1:5000/login")
    print("Admin Login:  http://127.0.0.1:5000/admin/login")
    print("Weather:      http://127.0.0.1:5000/weather")
    print("AI Chatbot:   http://127.0.0.1:5000/chatbot")

    print("================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
