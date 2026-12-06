"""Verify the Streamlit workflow with an isolated account and catalogue."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from test_watchlist import PASSWORD, sample_recommender

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class StreamlitTest(unittest.TestCase):
    def test_guest_search_and_rating(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ, {"WATCHLIST_DB": str(Path(temporary) / "profiles.sqlite3")},
        ), patch("watchlist.registry.Registry.current", return_value=sample_recommender()):
            app = AppTest.from_file(str(APP)).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, "watchlist")
            app.text_input[0].input("Double Take")
            app.button(key="FormSubmitter:catalogue-Search").click().run()
            app.button(key="catalogue_3").click().run()
            self.assertEqual(app.text_input(key="login_username").proto.autocomplete, "username")
            self.assertEqual(app.text_input(key="login_password").proto.autocomplete, "current-password")
            app.segmented_control(key="auth_mode").set_value("Create account").run()
            self.assertEqual(app.text_input(key="register_password").proto.autocomplete, "new-password")
            app.text_input(key="register_username").input("streamlit_user")
            app.text_input(key="register_password").input(PASSWORD)
            app.button(key="FormSubmitter:register-Create account").click().run()
            app.pills(key="favourite_genres").set_value(["Comedy"])
            app.button(key="FormSubmitter:preferences-Save preferences").click().run()
            self.assertTrue(any("favourite genres" in text.value for text in app.caption))

            app.button(key="catalogue_3").click().run()
            app.feedback(key="stars_3").set_value(4).run()
            next(button for button in app.button if button.label == "Save rating").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(any(button.key == "pick_3" for button in app.button))
            self.assertEqual(app.button(key="catalogue_3").label, "Edit 5/5")
            self.assertEqual(app.menu_button(key="account_menu").label, "streamlit_user")

            app.menu_button(key="account_menu").click("Preferences").run()
            self.assertEqual(app.pills(key="favourite_genres").value, ["Comedy"])
            app.pills(key="favourite_genres").set_value(["Drama"])
            app.button(key="FormSubmitter:preferences-Cancel").click().run()
            app.menu_button(key="account_menu").click("Your ratings").run()
            self.assertEqual(app.header[0].value, "Your ratings")
            app.button(key="history_3").click().run()
            self.assertEqual(app.feedback(key="stars_3").value, 4)
            app.feedback(key="stars_3").set_value(0).run()
            next(button for button in app.button if button.label == "Save rating").click().run()
            self.assertEqual(app.button(key="history_3").label, "Edit 1/5")
            release = next(button for button in app.button if button.label == "Back to catalogue")
            release.click().run()
            self.assertEqual(app.button(key="catalogue_3").label, "Edit 1/5")

            app.menu_button(key="account_menu").click("Sign out").run()
            next(button for button in app.button if button.label == "Sign in").click().run()
            app.text_input(key="login_username").input("streamlit_user")
            app.text_input(key="login_password").input(PASSWORD)
            app.button(key="FormSubmitter:login-Sign in").click().run()
            app.menu_button(key="account_menu").click("Your ratings").run()
            self.assertEqual(app.button(key="history_3").label, "Edit 1/5")
            self.assertFalse(app.exception)
