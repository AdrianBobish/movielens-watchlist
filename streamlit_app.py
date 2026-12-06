import logging
import os
from pathlib import Path

import streamlit as st

from watchlist.application import WatchlistService, database_path, registry_path
from watchlist.registry import Registry
from watchlist.storage import Store

AUTOFILL_FORM = Path(__file__).with_name("watchlist") / "auth_form.html"


@st.cache_resource
def resources(database, registry):
    return Store(database), Registry(registry)


@st.cache_resource
def application(store_path, registry_dir, version, _model, _store):
    return WatchlistService(_model, _store)


def notice(message):
    st.session_state["notice"] = message
    st.rerun(scope="app")


@st.dialog("Account", on_dismiss="rerun")
def account(service):
    mode = st.segmented_control(
        "Account action", ("Sign in", "Create account"), default="Sign in", required=True,
        label_visibility="collapsed", key="auth_mode", width="stretch",
    )
    register = mode == "Create account"
    form_key = "register" if register else "login"
    with st.form(form_key, border=False):
        username = st.text_input("Username", key=f"{form_key}_username", autocomplete="username")
        password = st.text_input(
            "Password", key=f"{form_key}_password", type="password",
            autocomplete="new-password" if register else "current-password",
        )
        submitted = st.form_submit_button(mode, type="primary")
        st.html(AUTOFILL_FORM.read_text(encoding="utf-8").replace("__AUTH_MODE__", form_key),
                unsafe_allow_javascript=True)
        if submitted:
            try:
                token = service.authenticate(username.strip(), password, register=register)
            except ValueError as error:
                st.error(str(error))
                return
            if token:
                st.session_state["session_token"] = token
                if register:
                    st.session_state["open_preferences"] = True
                notice("Signed in.")
            st.error("Username or password is incorrect.")


@st.dialog("Preferences")
def preferences(service, user, state, onboarding=False):
    with st.form("preferences", border=False):
        genres = st.pills("Favourite genres", state["genres"], selection_mode="multi",
                          default=state["selected_genres"], key="favourite_genres", wrap=True)
        discovery = st.checkbox("Include occasional discovery picks", value=state["discovery"])
        save, skip = st.columns(2)
        if save.form_submit_button("Save preferences", type="primary"):
            service.save_preferences(user["id"], genres, discovery)
            notice("Preferences saved.")
        if skip.form_submit_button("Skip" if onboarding else "Cancel"):
            st.rerun(scope="app")


@st.dialog("Rate a film", on_dismiss="rerun")
def rate_movie(service, user, movie):
    st.subheader(movie["title"])
    genre_caption(movie)
    current = movie["stars"]
    selected = st.feedback("stars", key=f"stars_{movie['id']}",
                           default=None if current is None else current - 1)
    stars = None if selected is None else selected + 1
    st.caption("Select a rating from 1 to 5 stars." if stars is None else f"{stars} of 5 stars")
    save, remove = st.columns(2)
    if save.button("Save rating", type="primary", disabled=stars is None):
        service.save_rating(user["id"], movie["id"], stars)
        notice("Rating saved. Your picks are up to date.")
    if movie["stars"] and remove.button("Remove rating"):
        service.remove_rating(user["id"], movie["id"])
        notice("Rating removed.")


def genre_caption(movie):
    st.caption(", ".join(movie["genres"]))


def rating_button(service, user, movie, key):
    label = f"Edit {movie['stars']}/5" if movie["stars"] else "Rate"
    if st.button(label, key=f"{key}_{movie['id']}", help=f"Rate {movie['title']}"):
        if user:
            rate_movie(service, user, movie)
        else:
            account(service)


def rated_movies(service, user, state):
    if st.button("Back to catalogue"):
        st.session_state.pop("show_ratings", None)
        st.rerun()
    st.header("Your ratings", anchor=False)
    if not state["history"]:
        st.info("Your rated films will appear here.")
        return
    count = state["ratings_count"]
    st.caption(f"{count} rated {'film' if count == 1 else 'films'}")
    for movie in state["history"]:
        with st.container(horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", border=True):
            with st.container(gap=None):
                st.text(movie["title"])
                genre_caption(movie)
            rating_button(service, user, movie, "history")


def catalogue(service, user):
    with st.form("catalogue", border=False):
        first, second = st.columns([3, 2])
        query = first.text_input("Film title", placeholder="Search by title")
        genre = second.selectbox("Genre", ("", *service.catalog.genres),
                                format_func=lambda value: value or "All genres")
        if st.form_submit_button("Search", type="primary"):
            st.session_state["catalogue_search"] = (query, genre)
            st.session_state["catalogue_page"] = 1

    query, genre = st.session_state.get("catalogue_search", ("", ""))
    page = st.session_state.get("catalogue_page", 1)
    results = service.browse(user, query, genre, page)
    pages = max(1, (results["total"] + 11) // 12)
    if page > pages:
        st.session_state["catalogue_page"] = pages
        st.rerun()
    if not results["movies"]:
        st.info("No films match these filters.")
        return
    for movie in results["movies"]:
        with st.container(horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", border=True):
            with st.container(gap=None):
                st.text(movie["title"])
                genre_caption(movie)
            rating_button(service, user, movie, "catalogue")
    if pages > 1:
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            if st.button("Previous", disabled=page == 1):
                st.session_state["catalogue_page"] = page - 1
                st.rerun()
            st.caption(f"Page {page} of {pages}")
            if st.button("Next", disabled=page == pages):
                st.session_state["catalogue_page"] = page + 1
                st.rerun()


def main():
    st.set_page_config(page_title="Watchlist", layout="centered")
    level = os.environ.get("WATCHLIST_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=level)
    logging.getLogger("watchlist").setLevel(level)
    st.html("""
        <style>
        .stApp header[data-testid="stHeader"] { background: transparent; }
        .stMainBlockContainer { max-width: 62rem; padding-top: 3.25rem; }
        .st-key-masthead h1 { font-size: 2rem; font-weight: 650; letter-spacing: -.045em; }
        [data-testid="stToastContainer"] { top: auto; bottom: 1rem; }
        .st-key-auth_mode button { font-weight: 600; }
        .st-key-auth_mode button[aria-checked="true"] { background: #20201e; color: #fff; }
        [data-testid="stFeedback"] button { min-width: 2.75rem; min-height: 2.75rem; }
        [data-testid="stFeedback"] button > span { display: none; }
        [data-testid="stFeedback"] button::before {
            content: "☆"; color: #4f4d47; font-size: 1.9rem; line-height: 1;
        }
        [data-testid="stFeedback"] button[data-testid="stFeedbackButtonActive"]::before {
            content: "★"; color: #825600;
        }
        @media (hover: hover) {
            [data-testid="stFeedback"] [role="radiogroup"]:has(button:hover) button::before {
                content: "☆"; color: #4f4d47;
            }
            [data-testid="stFeedback"] [role="radiogroup"]:has(button:hover)
            button:is(:hover, :has(~ button:hover))::before {
                content: "★"; color: #825600;
            }
        }
        .st-key-picks [data-testid="stMarkdownContainer"] p { overflow-wrap: anywhere; }
        .st-key-picks [data-testid="stCaptionContainer"] { color: #565550; }
        </style>
    """)
    try:
        db, reg = database_path(), registry_path()
        store, registry = resources(db, reg)
        model = registry.current()
        service = application(db, reg, model.version, model, store)
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    token = st.session_state.get("session_token")
    user = store.user(token)
    state = service.dashboard(user)
    with st.container(key="masthead", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):
        st.title("watchlist", anchor=False)
        if user:
            action = st.menu_button(user["username"], ("Preferences", "Your ratings", "Sign out"),
                                    key="account_menu")
        elif st.button("Sign in"):
            account(service)
    if user:
        if action == "Sign out":
            store.logout(token)
            st.session_state.pop("session_token", None)
            st.session_state.pop("show_ratings", None)
            notice("Signed out.")
        if action == "Your ratings":
            st.session_state["show_ratings"] = True
        onboarding = st.session_state.pop("open_preferences", False)
        if action == "Preferences" or onboarding:
            preferences(service, user, state, onboarding=onboarding)
    if message := st.session_state.pop("notice", None):
        st.toast(message)

    if user and st.session_state.get("show_ratings"):
        rated_movies(service, user, state)
        return

    st.header("Your next three", anchor=False)
    if state["path"] == "popular":
        st.caption("Popular picks. Rate films to personalise your recommendations.")
    elif state["path"] == "genres":
        st.caption("Based on your favourite genres.")
    if not state["recommendations"]:
        st.info("You’ve rated every film in the catalogue.")
    with st.container(key="picks"):
        for column, movie in zip(st.columns(3), state["recommendations"]):
            with column.container(border=True):
                st.text(movie["title"])
                genre_caption(movie)
                if movie["reason"].startswith("Discovery"):
                    st.caption(movie["reason"])
                rating_button(service, user, movie, "pick")

    st.header("Catalogue", anchor=False)
    catalogue(service, user)


main()
