import streamlit as st
import numpy as np
import cv2
import joblib
import mediapipe as mp
from pathlib import Path


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="FitGuide AI",
    page_icon="🪷",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SEARCH_ROOTS = [
    BASE_DIR,
    BASE_DIR / "training",
    BASE_DIR / "training" / "notebooks",
    BASE_DIR / "Models",
    BASE_DIR / "models",
    BASE_DIR / "training" / "Models",
    BASE_DIR / "training" / "models",
    BASE_DIR / "training" / "notebooks" / "Models",
    BASE_DIR / "training" / "notebooks" / "models",
]


# ============================================================
# 20 POSES
# ============================================================

POSE_DISPLAY_NAMES = {
    "Boat_Pose_or_Paripurna_Navasana_": "Boat Pose",
    "Bound_Angle_Pose_or_Baddha_Konasana_": "Bound Angle Pose",
    "Bow_Pose_or_Dhanurasana_": "Bow Pose",
    "Bridge_Pose_or_Setu_Bandha_Sarvangasana_": "Bridge Pose",
    "Camel_Pose_or_Ustrasana_": "Camel Pose",
    "Cat_Cow_Pose_or_Marjaryasana_": "Cat-Cow Pose",
    "Chair_Pose_or_Utkatasana_": "Chair Pose",
    "Child_Pose_or_Balasana_": "Child's Pose",
    "Cobra_Pose_or_Bhujangasana_": "Cobra Pose",
    "Corpse_Pose_or_Savasana_": "Savasana",
    "Downward-Facing_Dog_pose_or_Adho_Mukha_Svanasana_": "Downward Dog",
    "Eagle_Pose_or_Garudasana_": "Eagle Pose",
    "Half_Moon_Pose_or_Ardha_Chandrasana_": "Half Moon Pose",
    "Low_Lunge_pose_or_Anjaneyasana_": "Low Lunge",
    "Plank_Pose_or_Kumbhakasana_": "Plank Pose",
    "Seated_Forward_Bend_pose_or_Paschimottanasana_":
        "Seated Forward Bend",
    "Tree_Pose_or_Vrksasana_": "Tree Pose",
    "Warrior_I_Pose_or_Virabhadrasana_I_": "Warrior I",
    "Warrior_II_Pose_or_Virabhadrasana_II_": "Warrior II",
    "Warrior_III_Pose_or_Virabhadrasana_III_": "Warrior III",
}


# Alternate spelling protection
POSE_ALIASES = {
    "Seated_Forward_Bend_pose_or_Paschimattanasana_":
        "Seated_Forward_Bend_pose_or_Paschimottanasana_",
}


# ============================================================
# MODEL PERFORMANCE
# ============================================================

TRAIN_ACCURACY = 99.37
VALIDATION_ACCURACY = 88.43
TEST_ACCURACY = 89.31

TRAIN_SAMPLES = 2875
VALID_SAMPLES = 830
TEST_SAMPLES = 449

LANDMARK_COUNT = 33
FEATURE_COUNT = 132
POSE_COUNT = 20


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

/* ---------- APP ---------- */

.stApp {
    background:
        radial-gradient(
            circle at 80% 0%,
            rgba(40, 120, 75, 0.14),
            transparent 35%
        ),
        #07100B;
}

.main .block-container {
    max-width: 1450px;
    padding-top: 38px;
    padding-bottom: 60px;
}


/* ---------- SIDEBAR ---------- */

section[data-testid="stSidebar"] {
    background: #09150F;
    border-right: 1px solid #1E3828;
}

section[data-testid="stSidebar"] > div {
    padding-top: 25px;
}

.sidebar-brand {
    font-size: 25px;
    font-weight: 850;
    color: #F4F8F5;
    margin-bottom: 2px;
}

.sidebar-brand span {
    color: #38E889;
}

.sidebar-subtitle {
    color: #71877A;
    font-size: 13px;
    margin-bottom: 20px;
}


/* ---------- HEADINGS ---------- */

h1 {
    font-size: 54px !important;
    font-weight: 850 !important;
    letter-spacing: -2px;
}

h2 {
    font-weight: 800 !important;
}

h3 {
    font-weight: 750 !important;
}

p {
    color: #A2B2A8;
}


/* ---------- EYEBROW ---------- */

.eyebrow {
    color: #3BEA8A;
    font-size: 12px;
    font-weight: 850;
    letter-spacing: 3px;
    margin-bottom: 12px;
}


/* ---------- HERO ---------- */

.hero {
    background:
        linear-gradient(
            135deg,
            #102219,
            #0A1710
        );
    border: 1px solid #294A36;
    border-radius: 24px;
    padding: 34px;
    margin-top: 18px;
}

.hero-description {
    font-size: 18px;
    line-height: 1.8;
    color: #A7B8AC;
    max-width: 900px;
}


/* ---------- CARDS ---------- */

.card {
    background: #0D1C14;
    border: 1px solid #244331;
    border-radius: 19px;
    padding: 24px;
}

.card-title {
    color: #F4F8F5;
    font-size: 19px;
    font-weight: 800;
    margin-bottom: 8px;
}

.card-text {
    color: #8FA499;
    line-height: 1.65;
}


/* ---------- METRIC CARDS ---------- */

div[data-testid="stMetric"] {
    background: #0D1C14;
    border: 1px solid #244331;
    border-radius: 18px;
    padding: 20px;
}

div[data-testid="stMetricLabel"] {
    color: #8EA598 !important;
}

div[data-testid="stMetricValue"] {
    color: #F5F8F6 !important;
}


/* ---------- BUTTONS ---------- */

.stButton > button {
    min-height: 46px;
    border-radius: 11px;
    border: 1px solid #31523E;
    background: #102117;
    color: #E9F4ED;
    font-weight: 750;
}

.stButton > button:hover {
    border-color: #3BEA8A;
    color: #3BEA8A;
    background: #142B1D;
}


/* ---------- INPUTS ---------- */

.stTextInput input,
.stSelectbox div,
.stRadio div {
    border-radius: 10px;
}


/* ---------- UPLOADER ---------- */

[data-testid="stFileUploader"] {
    background: #0B1912;
    border: 1px dashed #31553F;
    border-radius: 16px;
    padding: 10px;
}


/* ---------- IMAGE ---------- */

img {
    border-radius: 15px;
}


/* ---------- POSE CARD ---------- */

.pose-card {
    background: #0D1C14;
    border: 1px solid #244331;
    border-radius: 18px;
    padding: 12px;
    margin-bottom: 10px;
}

.pose-card-title {
    color: #F2F7F4;
    font-weight: 800;
    font-size: 16px;
    padding: 8px 3px 3px 3px;
}

.pose-card-subtitle {
    color: #71877A;
    font-size: 12px;
    padding: 2px 3px 5px 3px;
}


/* ---------- RESULT ---------- */

.result-card {
    background:
        linear-gradient(
            135deg,
            #10281A,
            #0B1911
        );
    border: 1px solid #3A7650;
    border-radius: 22px;
    padding: 28px;
}

.confidence-label {
    color: #7F9889;
    font-size: 13px;
    letter-spacing: 1px;
    font-weight: 700;
}

.confidence-value {
    color: #42EC8B;
    font-size: 38px;
    font-weight: 850;
}


/* ---------- FOOTER ---------- */

.footer {
    text-align: center;
    color: #52665A;
    font-size: 13px;
    padding-top: 30px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# FILE FINDER
# ============================================================

def find_file(names):

    for root in SEARCH_ROOTS:

        if not root.exists():
            continue

        for name in names:

            path = root / name

            if path.exists() and path.is_file():
                return path

    # Recursive fallback
    for name in names:

        try:

            matches = list(
                BASE_DIR.rglob(name)
            )

            if matches:
                return matches[0]

        except Exception:
            pass

    return None


MODEL_PATH = find_file(
    [
        "fitguide_pose_model_20.pkl",
        "fitguide_pose_model.pkl",
    ]
)

SCALER_PATH = find_file(
    [
        "fitguide_pose_scaler_20.pkl",
        "fitguide_pose_scaler.pkl",
    ]
)

CLASSES_PATH = find_file(
    [
        "fitguide_pose_classes_20.pkl",
        "fitguide_pose_classes.pkl",
    ]
)

TASK_PATH = find_file(
    [
        "pose_landmarker_lite.task",
    ]
)


# ============================================================
# MODEL STATUS
# ============================================================

MODEL_READY = (
    MODEL_PATH is not None
    and SCALER_PATH is not None
    and CLASSES_PATH is not None
    and TASK_PATH is not None
)


# ============================================================
# NORMALIZE
# ============================================================

def normalize(value):

    return (
        str(value)
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )


# ============================================================
# IMAGE DATABASE
# ============================================================

@st.cache_data
def create_image_database():

    database = {}

    dataset_roots = [
        BASE_DIR / "dataset",
        BASE_DIR / "training" / "dataset",
        BASE_DIR / "training" / "data",
        BASE_DIR / "data",
        BASE_DIR / "Models" / "20_pose",
        BASE_DIR / "training" / "Models" / "20_pose",
        BASE_DIR / "training" / "notebooks" / "Models" / "20_pose",
        BASE_DIR / "20_pose",
    ]

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    for root in dataset_roots:

        if not root.exists():
            continue

        try:

            for folder in root.rglob("*"):

                if not folder.is_dir():
                    continue

                try:

                    images = [
                        p for p in folder.iterdir()
                        if (
                            p.is_file()
                            and p.suffix.lower()
                            in extensions
                        )
                    ]

                except Exception:
                    continue

                if images:
                    database[
                        folder.name
                    ] = str(images[0])

        except Exception:
            continue

    return database


IMAGE_DATABASE = create_image_database()


# ============================================================
# GET POSE IMAGE
# ============================================================

def get_pose_image(folder_name):

    wanted = normalize(folder_name)

    # First use the cached image database.
    for folder, image_path in IMAGE_DATABASE.items():

        current = normalize(folder)

        if current == wanted:
            return image_path

    for folder, image_path in IMAGE_DATABASE.items():

        current = normalize(folder)

        if wanted in current or current in wanted:
            return image_path

    # Robust fallback: search all likely project folders
    # recursively for a matching pose directory.
    search_roots = [
        BASE_DIR / "dataset",
        BASE_DIR / "training" / "dataset",
        BASE_DIR / "training" / "data",
        BASE_DIR / "data",
        BASE_DIR / "Models" / "20_pose",
        BASE_DIR / "training" / "Models" / "20_pose",
        BASE_DIR / "training" / "notebooks" / "Models" / "20_pose",
        BASE_DIR / "20_pose",
    ]

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
    }

    for root in search_roots:

        if not root.exists():
            continue

        try:

            for folder in root.rglob("*"):

                if not folder.is_dir():
                    continue

                current = normalize(folder.name)

                if (
                    current == wanted
                    or wanted in current
                    or current in wanted
                ):

                    try:

                        images = sorted(
                            [
                                item
                                for item in folder.iterdir()
                                if (
                                    item.is_file()
                                    and item.suffix.lower()
                                    in image_extensions
                                )
                            ]
                        )

                    except Exception:
                        images = []

                    if images:
                        return str(images[0])

        except Exception:
            continue

    return None



# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if MODEL_PATH is None:
        raise FileNotFoundError(
            "fitguide_pose_model.pkl not found."
        )

    if SCALER_PATH is None:
        raise FileNotFoundError(
            "fitguide_pose_scaler.pkl not found."
        )

    if CLASSES_PATH is None:
        raise FileNotFoundError(
            "fitguide_pose_classes.pkl not found."
        )

    if TASK_PATH is None:
        raise FileNotFoundError(
            "pose_landmarker_lite.task not found."
        )

    model = joblib.load(
        MODEL_PATH
    )

    scaler = joblib.load(
        SCALER_PATH
    )

    classes = list(
        joblib.load(
            CLASSES_PATH
        )
    )

    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(
            TASK_PATH
        )
    )

    options = (
        mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=(
                mp.tasks.vision.RunningMode.IMAGE
            ),
            num_poses=1,
        )
    )

    landmarker = (
        mp.tasks.vision.PoseLandmarker
        .create_from_options(
            options
        )
    )

    return (
        model,
        scaler,
        classes,
        landmarker,
    )


# ============================================================
# PREDICT
# ============================================================

def predict_pose(image):

    model, scaler, classes, landmarker = (
        load_model()
    )

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb,
    )

    result = landmarker.detect(
        mp_image
    )

    if not result.pose_landmarks:
        return None, 0.0, None

    landmarks = result.pose_landmarks[0]

    features = []

    for point in landmarks:

        features.extend(
            [
                point.x,
                point.y,
                point.z,
                point.visibility,
            ]
        )

    features = np.asarray(
        features,
        dtype=np.float32,
    )

    if len(features) != 132:

        raise ValueError(
            f"Expected 132 features, "
            f"received {len(features)}."
        )

    scaled = scaler.transform(
        features.reshape(1, -1)
    )

    prediction = model.predict(
        scaled
    )[0]

    # Class index
    if isinstance(
        prediction,
        (int, np.integer),
    ):

        class_index = int(prediction)

        predicted_class = classes[
            class_index
        ]

    else:

        predicted_class = prediction

    confidence = 0.0
    probabilities = None

    if hasattr(
        model,
        "predict_proba",
    ):

        probabilities = (
            model.predict_proba(
                scaled
            )[0]
        )

        try:

            class_index = classes.index(
                predicted_class
            )

            confidence = (
                probabilities[class_index]
                * 100
            )

        except Exception:

            confidence = 0.0

    return (
        predicted_class,
        confidence,
        probabilities,
    )


# ============================================================
# READABLE POSE NAME
# ============================================================

def readable_pose(name):

    if name in POSE_DISPLAY_NAMES:
        return POSE_DISPLAY_NAMES[name]

    clean = str(name)

    clean = clean.replace(
        "_",
        " ",
    )

    clean = clean.replace(
        "or",
        " / ",
    )

    return clean.strip()


# ============================================================
# FEATURE VISUALS
# ============================================================

def create_feature_visual(title, value, subtitle, visual_type):

    canvas = np.zeros(
        (300, 760, 3),
        dtype=np.uint8,
    )

    canvas[:] = (13, 28, 20)

    # Border
    cv2.rectangle(
        canvas,
        (2, 2),
        (757, 297),
        (55, 105, 72),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        title,
        (35, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (59, 234, 138),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        value,
        (35, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.5,
        (245, 248, 245),
        4,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        subtitle,
        (38, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (150, 175, 160),
        1,
        cv2.LINE_AA,
    )

    if visual_type == "landmark":

        # Simple human landmark illustration
        points = {
            "head": (610, 75),
            "shoulder_l": (570, 115),
            "shoulder_r": (650, 115),
            "elbow_l": (535, 165),
            "elbow_r": (685, 165),
            "wrist_l": (505, 210),
            "wrist_r": (715, 210),
            "hip_l": (585, 175),
            "hip_r": (635, 175),
            "knee_l": (560, 225),
            "knee_r": (660, 225),
            "ankle_l": (535, 275),
            "ankle_r": (685, 275),
        }

        connections = [
            ("shoulder_l", "shoulder_r"),
            ("shoulder_l", "elbow_l"),
            ("elbow_l", "wrist_l"),
            ("shoulder_r", "elbow_r"),
            ("elbow_r", "wrist_r"),
            ("shoulder_l", "hip_l"),
            ("shoulder_r", "hip_r"),
            ("hip_l", "hip_r"),
            ("hip_l", "knee_l"),
            ("knee_l", "ankle_l"),
            ("hip_r", "knee_r"),
            ("knee_r", "ankle_r"),
        ]

        for p1, p2 in connections:

            cv2.line(
                canvas,
                points[p1],
                points[p2],
                (95, 180, 125),
                3,
                cv2.LINE_AA,
            )

        cv2.circle(
            canvas,
            points["head"],
            25,
            (59, 234, 138),
            3,
            cv2.LINE_AA,
        )

        for point in points.values():

            cv2.circle(
                canvas,
                point,
                5,
                (240, 248, 243),
                -1,
                cv2.LINE_AA,
            )

    else:

        # Feature-vector illustration
        x0 = 520
        y0 = 85

        for row in range(4):

            for col in range(6):

                x = x0 + col * 34
                y = y0 + row * 38

                cv2.rectangle(
                    canvas,
                    (x, y),
                    (x + 22, y + 22),
                    (54, 125, 82),
                    -1,
                    cv2.LINE_AA,
                )

        cv2.putText(
            canvas,
            "x₁   x₂   x₃   ...   x₁₃₂",
            (505, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (175, 198, 183),
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB,
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            🪷 FitGuide <span>AI</span>
        </div>

        <div class="sidebar-subtitle">
            Intelligent Yoga & Fitness Coach
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Pose Analyzer",
            "Pose Library",
            "AI Performance",
            "About",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    if MODEL_READY:

        st.success(
            "AI MODEL READY"
        )

    else:

        st.warning(
            "MODEL FILES CHECK NEEDED"
        )

    st.caption(
        "20 Yoga Poses"
    )

    st.caption(
        "MediaPipe • SVM • 132 Features"
    )


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="eyebrow">AI FITNESS PLATFORM</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "<h1 style='color:#F5F7F5 !important;'>FitGuide AI</h1>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <div class="hero-description">
                Your intelligent yoga companion for pose
                recognition. Capture your posture, let AI
                analyze your body landmarks, and understand
                the yoga pose you are performing.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # Metrics
    st.markdown(
        "<h2 style='color:#F5F7F5 !important;'>Model Overview</h2>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Test Accuracy",
            "89.31%",
        )

    with c2:
        st.metric(
            "Validation",
            "88.43%",
        )

    with c3:
        st.metric(
            "Supported Poses",
            "20",
        )

    with c4:
        st.metric(
            "Body Landmarks",
            "33",
        )

    st.write("")

    st.subheader(
        "How FitGuide AI Works"
    )

    a, b, c = st.columns(3)

    with a:

        st.markdown(
            """
            <div class="card">
                <div class="card-title">
                    📷 Capture
                </div>
                <div class="card-text">
                    Use your camera or upload a clear
                    yoga posture image.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with b:

        st.markdown(
            """
            <div class="card">
                <div class="card-title">
                    🦴 Analyze
                </div>
                <div class="card-text">
                    MediaPipe extracts 33 body landmarks
                    and converts them into 132 features.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c:

        st.markdown(
            """
            <div class="card">
                <div class="card-title">
                    🎯 Recognize
                </div>
                <div class="card-text">
                    The trained SVM model compares the
                    extracted posture with the learned poses.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    st.info(
        "FitGuide AI recognizes the 20 poses included in the current trained model."
    )


# ============================================================
# POSE ANALYZER
# ============================================================

elif page == "Pose Analyzer":

    st.markdown(
        '<div class="eyebrow">LIVE AI ANALYSIS</div>',
        unsafe_allow_html=True,
    )

    st.title(
        "Pose Analyzer"
    )

    st.write(
        "Capture or upload a yoga pose and let FitGuide AI recognize it."
    )

    st.write("")

    input_method = st.radio(
        "Choose input method",
        [
            "Camera",
            "Upload Image",
        ],
        horizontal=True,
    )

    image = None

    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------

    if input_method == "Camera":

        camera_image = st.camera_input(
            "Capture your yoga pose",
        )

        if camera_image is not None:

            data = np.frombuffer(
                camera_image.getvalue(),
                dtype=np.uint8,
            )

            image = cv2.imdecode(
                data,
                cv2.IMREAD_COLOR,
            )

    # --------------------------------------------------------
    # UPLOAD
    # --------------------------------------------------------

    else:

        uploaded = st.file_uploader(
            "Upload a yoga pose image",
            type=[
                "jpg",
                "jpeg",
                "png",
                "webp",
            ],
        )

        if uploaded is not None:

            data = np.frombuffer(
                uploaded.getvalue(),
                dtype=np.uint8,
            )

            image = cv2.imdecode(
                data,
                cv2.IMREAD_COLOR,
            )

    # --------------------------------------------------------
    # IMAGE PREVIEW
    # --------------------------------------------------------

    if image is not None:

        st.divider()

        left, right = st.columns(
            [1.1, 0.9],
            gap="large",
        )

        with left:

            st.subheader(
                "Your Pose"
            )

            st.image(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB,
                ),
                use_container_width=True,
            )

        with right:

            st.subheader(
                "AI Analysis"
            )

            st.write(
                "Your image is ready for recognition."
            )

            analyze = st.button(
                "✨ Analyze Pose",
                use_container_width=True,
            )

            if analyze:

                try:

                    with st.spinner(
                        "Analyzing your posture..."
                    ):

                        predicted, confidence, probabilities = (
                            predict_pose(
                                image
                            )
                        )

                    if predicted is None:

                        st.warning(
                            "No human pose detected."
                        )

                        st.info(
                            "Keep your complete body visible "
                            "and try again."
                        )

                    else:

                        pose_name = readable_pose(
                            predicted
                        )

                        st.html(
                            f"""
                            <div class="result-card">
                                <div class="eyebrow">RECOGNIZED POSE</div>
                                <h2>{pose_name}</h2>
                                <div class="confidence-label">RECOGNITION CONFIDENCE</div>
                                <div class="confidence-value">{confidence:.2f}%</div>
                            </div>
                            """
                        )

                        st.write("")

                        st.progress(
                            min(
                                confidence / 100,
                                1.0,
                            )
                        )

                        if confidence >= 90:

                            st.success(
                                "Excellent recognition confidence."
                            )

                        elif confidence >= 75:

                            st.info(
                                "Good recognition confidence."
                            )

                        elif confidence >= 60:

                            st.warning(
                                "Moderate confidence. "
                                "Try a clearer full-body image."
                            )

                        else:

                            st.warning(
                                "Low confidence. "
                                "Try another image."
                            )

                        # Other predictions
                        if probabilities is not None:

                            st.write("")

                            st.subheader(
                                "Other Likely Poses"
                            )

                            model, scaler, classes, detector = (
                                load_model()
                            )

                            top = np.argsort(
                                probabilities
                            )[::-1][:3]

                            for idx in top:

                                name = readable_pose(
                                    classes[idx]
                                )

                                score = (
                                    probabilities[idx]
                                    * 100
                                )

                                st.write(
                                    f"**{name}** — "
                                    f"{score:.1f}%"
                                )

                except Exception as error:

                    st.error(
                        "The image could not be analyzed. Please try another clear, full-body image."
                    )

    else:

        st.info(
            "Capture an image or upload one to start analysis."
        )


# ============================================================
# POSE LIBRARY
# ============================================================

elif page == "Pose Library":

    st.markdown(
        '<div class="eyebrow">YOGA COLLECTION</div>',
        unsafe_allow_html=True,
    )

    st.title(
        "Pose Library"
    )

    st.write(
        "Explore the yoga poses included in the FitGuide AI model."
    )

    search = st.text_input(
        "Search poses",
        placeholder="Search Cobra, Warrior, Tree, Boat...",
    )

    if search.strip():

        filtered = [
            (folder, name)
            for folder, name
            in POSE_DISPLAY_NAMES.items()
            if search.lower()
            in name.lower()
        ]

    else:

        filtered = list(
            POSE_DISPLAY_NAMES.items()
        )

    st.caption(
        f"{len(filtered)} poses"
    )

    st.write("")

    # Four-column grid
    for start in range(
        0,
        len(filtered),
        4,
    ):

        row = filtered[
            start:start + 4
        ]

        columns = st.columns(
            4,
            gap="large",
        )

        for column, (folder, name) in zip(
            columns,
            row,
        ):

            with column:

                image_path = get_pose_image(
                    folder
                )

                if image_path is None:

                    alias = POSE_ALIASES.get(
                        folder
                    )

                    if alias:

                        image_path = get_pose_image(
                            alias
                        )

                if (
                    image_path
                    and Path(
                        image_path
                    ).exists()
                ):

                    st.image(
                        image_path,
                        use_container_width=True,
                    )

                else:

                    st.markdown(
                        """
                        <div style="
                            height:210px;
                            border-radius:15px;
                            background:
                                linear-gradient(
                                    135deg,
                                    #10251A,
                                    #0B1710
                                );
                            border:1px solid #294936;
                            display:flex;
                            align-items:center;
                            justify-content:center;
                            font-size:60px;
                        ">
                            🧘
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.html(
                    f"""
                    <div class="pose-card">
                        <div class="pose-card-title">
                            {name}
                        </div>
                        <div class="pose-card-subtitle">
                            Available in FitGuide AI
                        </div>
                    </div>
                    """
                )


# ============================================================
# AI PERFORMANCE
# ============================================================

elif page == "AI Performance":

    st.markdown(
        '<div class="eyebrow">MODEL PERFORMANCE</div>',
        unsafe_allow_html=True,
    )

    st.title(
        "AI Performance"
    )

    st.write(
        "Evaluation results from the current 20-pose model."
    )

    st.write("")

    a, b, c = st.columns(3)

    a.metric(
        "Training Accuracy",
        "99.37%",
    )

    b.metric(
        "Validation Accuracy",
        "88.43%",
    )

    c.metric(
        "Test Accuracy",
        "89.31%",
    )

    st.write("")

    st.subheader(
        "Dataset"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Training Samples",
        "2,875",
    )

    b.metric(
        "Validation Samples",
        "830",
    )

    c.metric(
        "Test Samples",
        "449",
    )

    d.metric(
        "Pose Classes",
        "20",
    )

    st.write("")

    st.subheader(
        "Feature Extraction"
    )

    a, b = st.columns(2, gap="large")

    with a:

        st.image(
            create_feature_visual(
                "BODY LANDMARKS",
                "33",
                "MediaPipe pose points",
                "landmark",
            ),
            use_container_width=True,
        )

        st.markdown(
            "<h3 style='color:#F5F7F5;'>Body Landmarks</h3>",
            unsafe_allow_html=True,
        )

        st.write(
            "MediaPipe detects 33 human body landmarks from the input image."
        )

    with b:

        st.image(
            create_feature_visual(
                "MODEL FEATURES",
                "132",
                "Input values for SVM",
                "features",
            ),
            use_container_width=True,
        )

        st.markdown(
            "<h3 style='color:#F5F7F5;'>ML Features</h3>",
            unsafe_allow_html=True,
        )

        st.write(
            "Landmark coordinates and visibility values form 132 model features."
        )

    st.write("")

    st.subheader(
        "Recognition Pipeline"
    )

    st.info(
        """
        Image Input
        → MediaPipe Pose Detection
        → 33 Body Landmarks
        → 132 Features
        → Feature Scaling
        → SVM Classification
        → Pose Recognition
        """
    )


# ============================================================
# ABOUT
# ============================================================

elif page == "About":

    st.markdown(
        '<div class="eyebrow">ABOUT THE PROJECT</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "<h1 style='color:#F5F7F5 !important;'>About FitGuide AI</h1>",
        unsafe_allow_html=True,
    )

    st.write(
        """
        FitGuide AI is an intelligent yoga pose recognition
        application that combines computer vision with
        machine learning to identify yoga postures from
        images or camera input.
        """
    )

    st.write("")

    st.markdown(
        "<h2 style='color:#F5F7F5 !important;'>Technology Stack</h2>",
        unsafe_allow_html=True,
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Computer Vision",
        "MediaPipe",
    )

    b.metric(
        "ML Algorithm",
        "SVM",
    )

    c.metric(
        "Landmarks",
        "33",
    )

    d.metric(
        "Features",
        "132",
    )

    st.write("")

    st.markdown(
        "<h2 style='color:#F5F7F5 !important;'>Model</h2>",
        unsafe_allow_html=True,
    )

    st.write(
        """
        The current model was trained using body landmark
        features extracted from yoga pose images. The
        trained classifier recognizes 20 yoga pose classes.
        """
    )

    st.write("")

    st.subheader(
        "Recognition Flow"
    )

    st.info(
        """
        Camera / Image
        ↓
        Pose Landmark Detection
        ↓
        Feature Extraction
        ↓
        Scaling
        ↓
        SVM Prediction
        ↓
        Yoga Pose + Confidence
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🪷 FitGuide AI
        <br>
        Intelligent Yoga Pose Recognition
    </div>
    """,
    unsafe_allow_html=True,
)