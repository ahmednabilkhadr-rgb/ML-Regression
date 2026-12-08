import flet as ft

from model import predict_patient, load_model


FEATURE_CONFIG = [
    ("age", "Age", "Age in years"),
    ("sex", "Sex", "0 = Female, 1 = Male"),
    ("cp", "Chest Pain Type", "Values: 1 - 4"),
    ("trestbps", "Resting Blood Pressure", "mm Hg"),
    ("chol", "Cholesterol", "mg/dl"),
    ("fbs", "Fasting Blood Sugar", "0 = No, 1 = Yes"),
    ("restecg", "Resting ECG", "Values: 0 - 2"),
    ("thalach", "Maximum Heart Rate", "Maximum heart rate"),
    ("exang", "Exercise Angina", "0 = No, 1 = Yes"),
    ("oldpeak", "Oldpeak", "ST depression"),
    ("slope", "Slope", "Values: 1 - 3"),
    ("ca", "Major Vessels", "Values: 0 - 3"),
    ("thal", "Thal", "Values: 3, 6, 7")
]

CATEGORICAL_FIELDS = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]


def main(page: ft.Page):

    page.title = "MediCore AI - Logistic Regression"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = "#080E14"
    page.padding = 25
    page.scroll = ft.ScrollMode.AUTO

    fields = {}

    result_text = ft.Text(
        "Enter patient information to get a prediction.",
        size=15,
        color="#AAB8C5"
    )

    probability_text = ft.Text(
        "",
        size=16,
        weight=ft.FontWeight.BOLD
    )

    status_text = ft.Text(
        "",
        size=13,
        color="#AAB8C5"
    )

    metrics_text = ft.Column(spacing=8)

    # CREATE INPUT FIELDS

    def create_field(name, label, hint):

        field = ft.TextField(
            label=label,
            hint_text=hint,
            width=270,
            border_color="#263746",
            focused_border_color="#00E5A8",
            cursor_color="#00E5A8",
            color="#FFFFFF",
            bgcolor="#111C27",
            keyboard_type=ft.KeyboardType.NUMBER
        )

        fields[name] = field

        return field

    # PREDICTION FUNCTION

    def predict_clicked(e):

        try:

            patient_data = {}

            for name, field in fields.items():

                value = field.value.strip() if field.value else ""

                if not value:
                    raise ValueError(
                        f"Please enter {name}."
                    )

                number = float(value)

                if name in CATEGORICAL_FIELDS:
                    if not number.is_integer():
                        raise ValueError(
                            f"{name} must be an integer category."
                        )

                patient_data[name] = number

            allowed_values = {
                "sex": [0, 1],
                "cp": [1, 2, 3, 4],
                "fbs": [0, 1],
                "restecg": [0, 1, 2],
                "exang": [0, 1],
                "slope": [1, 2, 3],
                "ca": [0, 1, 2, 3],
                "thal": [3, 6, 7]
            }

            for name, allowed in allowed_values.items():

                if patient_data[name] not in allowed:

                    raise ValueError(
                        f"Invalid value for {name}. "
                        f"Allowed values: {allowed}"
                    )

            result = predict_patient(patient_data)

            prediction = result["prediction"]
            probability = result["probability"] * 100

            if prediction == 1:

                result_text.value = (
                    "Model Output: Heart Disease Class"
                )

                result_text.color = "#FF6B6B"

            else:

                result_text.value = (
                    "Model Output: No Heart Disease Class"
                )

                result_text.color = "#00E5A8"

            probability_text.value = (
                f"Model estimated probability: "
                f"{probability:.2f}%"
            )

            status_text.value = (
                "Educational ML prediction only. "
                "This is not a medical diagnosis."
            )

        except ValueError as error:

            result_text.value = "Input Error"
            result_text.color = "#FF6B6B"

            probability_text.value = str(error)
            status_text.value = ""

        except Exception as error:

            result_text.value = "Prediction Error"
            result_text.color = "#FF6B6B"

            probability_text.value = str(error)
            status_text.value = ""

        page.update()

    # CLEAR FUNCTION

    def clear_fields(e):

        for field in fields.values():
            field.value = ""

        result_text.value = (
            "Enter patient information to get a prediction."
        )

        result_text.color = "#AAB8C5"
        probability_text.value = ""
        status_text.value = ""

        page.update()

    # HEADER

    header = ft.Column(
        controls=[
            ft.Text(
                "MEDICORE AI",
                size=32,
                weight=ft.FontWeight.BOLD,
                color="#00E5A8"
            ),
            ft.Text(
                "Heart Disease Prediction System",
                size=19,
                color="#FFFFFF"
            ),
            ft.Text(
                "Machine Learning | Logistic Regression",
                size=13,
                color="#00CFFF"
            )
        ],
        spacing=7
    )

    # INPUT SECTION

    input_controls = []

    for name, label, hint in FEATURE_CONFIG:

        input_controls.append(
            create_field(name, label, hint)
        )

    input_section = ft.Container(
        content=ft.Column(
            controls=[
                ft.Text(
                    "PATIENT INFORMATION",
                    size=18,
                    weight=ft.FontWeight.BOLD,
                    color="#00E5A8"
                ),

                ft.Text(
                    "Enter all 13 dataset features.",
                    size=13,
                    color="#AAB8C5"
                ),

                ft.ResponsiveRow(
                    controls=[
                        ft.Container(
                            content=field,
                            col={
                                "xs": 12,
                                "sm": 6,
                                "md": 4
                            }
                        )
                        for field in input_controls
                    ],
                    spacing=12,
                    run_spacing=12
                )
            ],
            spacing=18
        ),

        bgcolor="#111C27",
        padding=22,
        border_radius=15,
        border=ft.Border.all(1, "#263746")
    )

    # RESULT SECTION

    result_section = ft.Container(
        content=ft.Column(
            controls=[
                ft.Text(
                    "PREDICTION RESULT",
                    size=18,
                    weight=ft.FontWeight.BOLD,
                    color="#00CFFF"
                ),

                result_text,
                probability_text,

                ft.Divider(
                    color="#263746"
                ),

                status_text
            ],
            spacing=12
        ),

        bgcolor="#111C27",
        padding=22,
        border_radius=15,
        border=ft.Border.all(1, "#263746")
    )

    # MODEL PERFORMANCE

    saved_data = load_model()
    metrics = saved_data["metrics"]

    for name, value in metrics.items():

        metrics_text.controls.append(
            ft.Row(
                controls=[
                    ft.Text(
                        name.replace("_", " ").title(),
                        color="#AAB8C5",
                        size=14
                    ),

                    ft.Text(
                        f"{value * 100:.2f}%",
                        color="#00E5A8",
                        weight=ft.FontWeight.BOLD,
                        size=14
                    )
                ],

                alignment=ft.MainAxisAlignment.SPACE_BETWEEN
            )
        )

    performance_section = ft.Container(
        content=ft.Column(
            controls=[
                ft.Text(
                    "MODEL PERFORMANCE",
                    size=18,
                    weight=ft.FontWeight.BOLD,
                    color="#00E5A8"
                ),

                metrics_text
            ],
            spacing=15
        ),

        bgcolor="#111C27",
        padding=22,
        border_radius=15,
        border=ft.Border.all(1, "#263746")
    )

    # BUTTONS

    buttons = ft.Row(
        controls=[
            ft.Button(
                "PREDICT",
                icon=ft.Icons.PSYCHOLOGY,
                bgcolor="#00E5A8",
                color="#080E14",
                on_click=predict_clicked
            ),

            ft.OutlinedButton(
                "CLEAR",
                icon=ft.Icons.RESTART_ALT,
                on_click=clear_fields
            )
        ],
        spacing=15
    )

    # MAIN PAGE

    page.add(
        ft.Container(
            content=ft.Column(
                controls=[
                    header,

                    ft.Divider(
                        color="#263746"
                    ),

                    input_section,
                    buttons,
                    result_section,
                    performance_section,

                    ft.Text(
                        "MediCore AI | Machine Learning Project",
                        color="#607080",
                        size=12,
                        text_align=ft.TextAlign.CENTER
                    )
                ],
                spacing=22
            ),
            width=1100
        )
    )