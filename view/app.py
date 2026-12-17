"""Desktop application screens and controller integration."""

import json

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import config

GRASP_TABLE_COLUMNS = (
    "id",
    "user_id",
    "gripper",
    "object",
    "x",
    "y",
    "z",
    "roll",
    "pitch",
    "yaw",
    "success",
    "shake_score",
)
MODEL_TABLE_COLUMNS = ("id", "classifier", "gripper", "object", "accuracy", "path")


def _format_result(result):
    if isinstance(result, (dict, list, tuple)):
        return json.dumps(result, indent=2, default=str)
    return str(result)


class StartMenuWindow(QWidget):
    def __init__(self, app):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = QLabel("Grasp Planner")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 30px; font-weight: 600;")
        subtitle = QLabel("Plan, test, and review robotic grasps")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(20)
        login = QPushButton("Log in")
        register = QPushButton("Create account")
        login.clicked.connect(lambda: app.show_login(False))
        register.clicked.connect(lambda: app.show_login(True))
        layout.addWidget(login)
        layout.addWidget(register)
        faq = QPushButton("FAQ")
        faq.clicked.connect(app.show_faq)
        layout.addWidget(faq)
        about = QPushButton("About")
        about.clicked.connect(app.show_about)
        layout.addWidget(about)


class LoginWindow(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title = QLabel("Log in")
        self.title.setStyleSheet("font-size: 24px; font-weight: 600;")
        self.username = QLineEdit()
        self.username.setPlaceholderText("Username")
        self.password = QLineEdit()
        self.password.setPlaceholderText("Password")
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.submit = QPushButton("Log in")
        self.submit.clicked.connect(self._submit)
        back = QPushButton("Back")
        back.clicked.connect(app.show_start)
        for widget in (self.title, self.username, self.password, self.submit, back):
            layout.addWidget(widget)

    def set_register_mode(self, register):
        self.register_mode = register
        self.title.setText("Create account" if register else "Log in")
        self.submit.setText("Register" if register else "Log in")

    def _submit(self):
        username = self.username.text().strip()
        password = self.password.text()
        if not username or not password:
            self.app.show_error("Enter both a username and password.")
            return
        method = "register" if self.register_mode else "login"
        result = self.app.invoke(method, username, password)
        if result is None or result is False:
            self.app.show_error(f"{method.capitalize()} was not successful.")
            return
        self.app.username = username
        self.app.show_main()


class MainWindow(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.welcome = QLabel()
        self.welcome.setStyleSheet("font-size: 22px; font-weight: 600;")
        settings = QPushButton("Settings")
        settings.clicked.connect(app.show_settings)
        logout = QPushButton("Log out")
        logout.clicked.connect(self._logout)
        faq = QPushButton("FAQ")
        faq.clicked.connect(app.show_faq)
        about = QPushButton("About")
        about.clicked.connect(app.show_about)
        header.addWidget(self.welcome)
        header.addStretch()
        header.addWidget(faq)
        header.addWidget(about)
        header.addWidget(settings)
        header.addWidget(logout)
        layout.addLayout(header)

        selectors = QHBoxLayout()
        self.gripper = QComboBox()
        self.gripper.addItems(
            ["TwoFingerGripper", "ThreeFingerGripper", "PandaGripper"]
        )
        self.object = QComboBox()
        self.object.addItems(["Cube", "Cylinder"])
        gripper_label = QLabel("Gripper")
        gripper_label.setBuddy(self.gripper)
        object_label = QLabel("Object")
        object_label.setBuddy(self.object)
        selectors.addWidget(gripper_label)
        selectors.addWidget(self.gripper)
        selectors.addWidget(object_label)
        selectors.addWidget(self.object)
        self.classifier = QComboBox()
        self.classifier.addItems(["SVM", "Logistic Regression", "Neural Network"])
        classifier_label = QLabel("Classifier")
        classifier_label.setBuddy(self.classifier)
        selectors.addWidget(classifier_label)
        selectors.addWidget(self.classifier)
        self.show_sim = QCheckBox("Show Run grasp in simulator (slower)")
        selectors.addWidget(self.show_sim)
        layout.addLayout(selectors)

        actions = (
            ("Run grasp", self._run_grasp),
            ("Generate dataset", self._generate_dataset),
            ("Train model", self._train_model),
            ("Run test", self._run_test),
            ("Run genetic algorithm", self._run_ga),
            ("Show best grasp", self._show_best_grasp),
            ("My grasps", self._my_grasps),
            ("My models", self._my_models),
            ("Delete selected", self._delete_selected),
            ("Generate PNG reports", self._generate_reports),
        )
        for label, callback in actions:
            button = QPushButton(label)
            button.clicked.connect(callback)
            layout.addWidget(button)

        self.output = QLabel("Choose an action to get started.")
        self.output.setWordWrap(True)
        self.output.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.output.setStyleSheet(
            "color: #111111; background: #f3f5f7; "
            "padding: 12px; border-radius: 6px;"
        )
        layout.addWidget(self.output, 1)
        self.grasps_title = QLabel("Your saved grasps")
        self.grasps_table = QTableWidget(0, len(GRASP_TABLE_COLUMNS))
        self.grasps_table.setHorizontalHeaderLabels(GRASP_TABLE_COLUMNS)
        self.grasps_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.grasps_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.grasps_table.setAlternatingRowColors(True)
        self.grasps_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.grasps_title.hide()
        self.grasps_table.hide()
        layout.addWidget(self.grasps_title)
        layout.addWidget(self.grasps_table, 2)

    def set_username(self, username):
        self.welcome.setText(f"Welcome, {username}")

    def _show_action_result(self, title, result):
        self.grasps_title.hide()
        self.grasps_table.hide()
        self.output.show()
        if result is None:
            self.output.setText(f"{title}: the controller returned no result.")
        else:
            self.output.setText(f"{title}\n{_format_result(result)}")

    def _invoke_with_wait(self, message, method, *args):
        wait = QProgressDialog(message, None, 0, 0, self)
        wait.setWindowTitle("Please wait")
        wait.setWindowModality(Qt.WindowModality.ApplicationModal)
        wait.setMinimumDuration(0)
        wait.setAutoClose(False)
        wait.setAutoReset(False)
        wait.setCancelButton(None)
        wait.setStyleSheet("QLabel { color: #111111; }")
        wait.show()
        QApplication.processEvents()
        try:
            return self.app.invoke(method, *args)
        finally:
            wait.close()

    def _run_grasp(self):
        result = self._invoke_with_wait(
            "Please wait while the grasp simulation runs...",
            "run_grasp", self.gripper.currentText(), self.object.currentText(),
            self.show_sim.isChecked()
        )
        if result is not _FAILED:
            self._show_action_result("Grasp result", result)

    def _generate_dataset(self):
        size = self.app.settings.dataset_size.value()
        if size % 2:
            self.app.show_error("Dataset size must be an even number.")
            return
        result = self._invoke_with_wait(
            "Please wait while the balanced dataset is generated. This may take a few minutes...",
            "generate_dataset",
            size,
            self.gripper.currentText(),
            self.object.currentText(),
        )
        if result is not _FAILED:
            self._show_action_result("Dataset generation", result)

    def _train_model(self):
        result = self._invoke_with_wait(
            "Please wait while the model is trained...",
            "train_model",
            self.classifier.currentText(),
        )
        if result is not _FAILED:
            self._show_action_result("Model training", result)

    def _run_test(self):
        result = self._invoke_with_wait(
            "Please wait while the grasp tests run...",
            "run_test",
            self.app.settings.dataset_size.value(),
        )
        if result is not _FAILED:
            self._show_action_result("Test result", result)

    def _run_ga(self):
        result = self._invoke_with_wait(
            "Please wait while the genetic algorithm runs...", "run_ga",
            self.gripper.currentText(),
            self.object.currentText(),
        )
        if result is not _FAILED:
            self._show_action_result("Genetic algorithm result", result)

    def _show_best_grasp(self):
        result = self._invoke_with_wait(
            "Showing the best grasp in the simulator...", "show_best_grasp"
        )
        if result is not _FAILED:
            self._show_action_result("Best grasp", result)

    def _my_grasps(self):
        result = self.app.invoke("my_grasps")
        if result is _FAILED:
            return
        if not isinstance(result, list):
            self.app.show_error("The controller returned an invalid grasp list.")
            return
        if not result:
            self.grasps_title.hide()
            self.grasps_table.hide()
            self.output.setText("No saved grasps yet.")
            self.output.show()
            return
        if any(not isinstance(row, dict) for row in result):
            self.app.show_error("The controller returned an invalid grasp row.")
            return
        missing = set().union(
            *(set(GRASP_TABLE_COLUMNS).difference(row) for row in result)
        )
        if missing:
            self.app.show_error(
                "Grasp records are missing fields: " + ", ".join(sorted(missing))
            )
            return

        self._show_table("grasp", "Your saved grasps", GRASP_TABLE_COLUMNS, result)

    def _my_models(self):
        result = self.app.invoke("my_models")
        if result is _FAILED:
            return
        if not isinstance(result, list):
            self.app.show_error("The controller returned an invalid model list.")
            return
        if not result:
            self.grasps_title.hide()
            self.grasps_table.hide()
            self.output.setText("No trained models yet.")
            self.output.show()
            return
        if any(not isinstance(row, dict) for row in result):
            self.app.show_error("The controller returned an invalid model row.")
            return
        missing = set().union(
            *(set(MODEL_TABLE_COLUMNS).difference(row) for row in result)
        )
        if missing:
            self.app.show_error(
                "Model records are missing fields: " + ", ".join(sorted(missing))
            )
            return
        self._show_table("model", "Your trained models", MODEL_TABLE_COLUMNS, result)

    def _show_table(self, kind, title, columns, rows):
        self.table_kind = kind
        self.grasps_title.setText(title)
        self.grasps_table.setColumnCount(len(columns))
        self.grasps_table.setHorizontalHeaderLabels(columns)
        self.grasps_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column_index, column in enumerate(columns):
                value = row.get(column)
                if column == "success":
                    text = "Success" if bool(value) else "Failure"
                elif column == "accuracy" and value is not None:
                    text = f"{float(value):.2%}"
                else:
                    text = "-" if value is None else str(value)
                self.grasps_table.setItem(
                    row_index, column_index, QTableWidgetItem(text)
                )
        self.grasps_title.show()
        self.grasps_table.show()
        self.output.hide()

    def _delete_selected(self):
        row = self.grasps_table.currentRow()
        if self.grasps_table.isHidden() or row < 0:
            self.app.show_error("Open My grasps or My models and select a row.")
            return
        item_id = int(self.grasps_table.item(row, 0).text())
        if self.table_kind == "grasp":
            self.app.invoke("delete_grasp", item_id)
            self._my_grasps()
        else:
            self.app.invoke("delete_model", item_id)
            self._my_models()

    def _generate_reports(self):
        result = self.app.invoke(
            "generate_reports", self.app.settings.output_dir.text()
        )
        if result is not _FAILED:
            self._show_action_result("PNG reports", result)

    def _logout(self):
        result = self.app.invoke("logout")
        if result is _FAILED:
            return
        if result is None or result is False:
            self.app.show_error("Log out was not successful.")
            return
        self.app.username = ""
        self.app.show_start()


class SettingsWindow(QWidget):
    def __init__(self, app):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Settings"))
        form = QFormLayout()
        self.dataset_size = QSpinBox()
        self.dataset_size.setRange(2, 10000)
        self.dataset_size.setSingleStep(2)
        self.dataset_size.setValue(120)
        self.output_dir = QLineEdit(str(config.DATA_DIR / "reports"))
        form.addRow("Dataset/test size", self.dataset_size)
        form.addRow("PNG output directory", self.output_dir)
        layout.addLayout(form)
        back = QPushButton("Save and return")
        back.clicked.connect(app.show_main)
        layout.addWidget(back)
        layout.addStretch()


class AboutWindow(QWidget):
    """Project overview and team attribution."""

    def __init__(self, app):
        super().__init__()
        layout = QVBoxLayout(self)
        title = QLabel("About the Grasp Planner")
        title.setStyleSheet("font-size: 22px; font-weight: 600;")
        layout.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setAccessibleName("About the Grasp Planner")
        content = QWidget()
        content_layout = QVBoxLayout(content)
        overview = QLabel(
            "The Grasp Planner is a COMP0213 team project for sampling, "
            "simulating, storing, classifying, and visualising robotic grasp "
            "attempts. It combines PyBullet, PyQt6, pandas, scikit-learn, "
            "Matplotlib, and SQLite."
        )
        overview.setWordWrap(True)
        content_layout.addWidget(overview)

        team = QLabel(
            "Project team: Jonah Wilson-Troy, Kaname Asaki, Viraj Nater, "
            "and Wisteria (Yitong Liu)."
        )
        team.setWordWrap(True)
        content_layout.addWidget(team)

        repository = QLabel(
            "Source repository: "
            '<a href="https://github.com/COMP0213/Group-05">'
            "github.com/COMP0213/Group-05</a>"
        )
        repository.setOpenExternalLinks(True)
        repository.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        content_layout.addWidget(repository)
        content_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        self.back_button = QPushButton("Back")
        self.back_button.clicked.connect(app.show_about_return)
        layout.addWidget(self.back_button)


class FAQWindow(QWidget):
    """Short answers to common questions about the application."""

    FAQ_ITEMS = (
        (
            "What does Run grasp do?",
            "It samples a grasp pose for the selected gripper and object, "
            "runs the attempt in PyBullet, and saves the outcome to your history.",
        ),
        (
            "Why does dataset generation take a while?",
            "The application simulates grasp attempts until it has the requested "
            "balanced set of successful and failed examples. A Please wait "
            "indicator appears while this operation is running.",
        ),
        (
            "Do I need to log in?",
            "Yes. Log in or create an account before generating datasets, "
            "running grasps, or viewing your saved grasp history.",
        ),
        (
            "Where are my files saved?",
            "Grasp history and account records are stored in the local database. "
            "Generated datasets are saved under data/, and PNG report files are "
            "written to the output directory shown in Settings.",
        ),
        (
            "How do I train and test a model?",
            "Generate a dataset first, then train the model. Run test uses the "
            "trained model to evaluate additional simulated grasps.",
        ),
        (
            "What does a successful grasp mean?",
            "The simulation labels a grasp successful when the object remains "
            "above the configured minimum lift height after the hold period.",
        ),
    )

    def __init__(self, app):
        super().__init__()
        layout = QVBoxLayout(self)
        title = QLabel("Frequently asked questions")
        title.setStyleSheet("font-size: 22px; font-weight: 600;")
        layout.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setAccessibleName("Frequently asked questions and answers")
        content = QWidget()
        content_layout = QVBoxLayout(content)
        for question, answer in self.FAQ_ITEMS:
            question_label = QLabel(question)
            question_label.setStyleSheet("font-weight: 600;")
            answer_label = QLabel(answer)
            answer_label.setWordWrap(True)
            answer_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            content_layout.addWidget(question_label)
            content_layout.addWidget(answer_label)
        content_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        self.back_button = QPushButton("Back")
        self.back_button.clicked.connect(app.show_faq_return)
        layout.addWidget(self.back_button)


_FAILED = object()


class GraspPlannerWindow(QMainWindow):
    """Main window coordinating screens and calls to the supplied controller."""

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.username = ""
        self.setWindowTitle("Grasp Planner")
        self.resize(760, 620)
        self.pages = QStackedWidget()
        self.setCentralWidget(self.pages)
        self.start_page = StartMenuWindow(self)
        self.login_page = LoginWindow(self)
        self.main_page = MainWindow(self)
        self.settings = SettingsWindow(self)
        self.faq_page = FAQWindow(self)
        self.about_page = AboutWindow(self)
        self._faq_return_page = self.start_page
        self._about_return_page = self.start_page
        for page in (
            self.start_page,
            self.login_page,
            self.main_page,
            self.settings,
            self.faq_page,
            self.about_page,
        ):
            self.pages.addWidget(page)
        self.show_start()

    def invoke(self, method, *args):
        callback = getattr(self.controller, method, None)
        if not callable(callback):
            self.show_error(f"The controller does not provide '{method}'.")
            return _FAILED
        try:
            return callback(*args)
        except Exception as error:
            self.show_error(f"{method} failed: {error}")
            return _FAILED

    def show_error(self, message):
        QMessageBox.warning(self, "Grasp Planner", message)

    def show_start(self):
        self.pages.setCurrentWidget(self.start_page)

    def show_login(self, register=False):
        self.login_page.set_register_mode(register)
        self.pages.setCurrentWidget(self.login_page)

    def show_main(self):
        self.main_page.set_username(self.username)
        self.pages.setCurrentWidget(self.main_page)

    def show_settings(self):
        self.pages.setCurrentWidget(self.settings)

    def show_faq(self):
        self._faq_return_page = self.pages.currentWidget()
        self.pages.setCurrentWidget(self.faq_page)

    def show_faq_return(self):
        self.pages.setCurrentWidget(self._faq_return_page)

    def show_about(self):
        self._about_return_page = self.pages.currentWidget()
        self.pages.setCurrentWidget(self.about_page)

    def show_about_return(self):
        self.pages.setCurrentWidget(self._about_return_page)
