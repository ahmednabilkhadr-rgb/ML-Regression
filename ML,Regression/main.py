import flet as ft

from model import train_model
from ui import main as start_ui


def run_project():

    print("=" * 45)
    print("       MEDICORE AI - LOGISTIC REGRESSION")
    print("=" * 45)

    print("\nStarting Machine Learning Pipeline...\n")

    try:
        train_model()

        print("\nStarting User Interface...")

        ft.run(start_ui)

    except Exception as error:

        print("\nProject Error:")
        print(error)


if __name__ == "__main__":

    run_project()