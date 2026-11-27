"use strict";

const byId = (id) => document.getElementById(id);
const session = {
  dashboard: null, page: 1, total: 0, filter: {}, movie: null, register: false,
};
const auth = byId("auth-form");
const preferences = byId("preferences-form");
const rating = byId("rating-form");

async function api(path, method = "GET", body) {
  const options = { method };
  if (body !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request could not be completed.");
  return data;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function movieCard(movie, recommendation = false) {
  const card = element("article", "", recommendation ? "pick" : "movie-card");
  const info = element("div");
  const title = element("h3", movie.title);
  const genres = element("p", movie.genres.join(" · "), "genres");
  info.append(...(recommendation ? [genres, title] : [title, genres]));
  card.append(info);
  if (recommendation) card.append(element("p", movie.reason, "pick-reason"));
  const button = element("button", movie.stars ? `${movie.stars}/5 · Edit rating` : "Rate film",
    "button button-outline");
  button.type = "button";
  button.setAttribute("aria-label", `${button.textContent} for ${movie.title}`);
  button.addEventListener("click", () => openRating(movie));
  card.append(button);
  return card;
}

function showStatus(message) {
  byId("status").textContent = message;
}

function renderDashboard(data) {
  session.dashboard = data;
  byId("account-button").textContent = data.user ? `Sign out · ${data.user}` : "Sign in";
  byId("preferences-button").hidden = !data.user;
  byId("history-section").hidden = !data.user;
  byId("hero-button").textContent = data.user ? "Set your preferences" : "Get personalised picks";
  byId("catalog-note").textContent = `${data.movie_count.toLocaleString()} films in MovieLens 1M`;
  byId("model-label").textContent = `Model ${data.model_version}`;
  const notes = {
    popular: "Popular, well-rated films to get you started.",
    genres: "Picks based on the genres you chose.",
    personalised: "Ranked from your ratings and the tastes of similar viewers.",
  };
  byId("picks-note").textContent = data.recommendations.length ? notes[data.path] : "You’ve rated all available films.";
  byId("recommendations").replaceChildren(...data.recommendations.map((movie) => movieCard(movie, true)));
  byId("history-note").textContent = data.ratings_count
    ? `${data.ratings_count} rated ${data.ratings_count === 1 ? "film" : "films"}`
    : "Rate a film in the catalogue to start your history.";
  byId("history").replaceChildren(...data.history.map((movie) => movieCard(movie)));
  const filter = byId("genre-filter");
  filter.replaceChildren(new Option("All genres", ""),
    ...data.genres.map((genre) => new Option(genre, genre)));
  filter.value = session.filter.genre || "";
}

let latestCatalogueRequest = 0;
async function loadCatalogue(requestedPage) {
  const request = ++latestCatalogueRequest;
  const query = new URLSearchParams({ ...session.filter, page: requestedPage });
  const data = await api(`/api/movies?${query}`);
  if (request !== latestCatalogueRequest) return;
  session.page = data.page;
  session.total = data.total;
  const pageCount = Math.max(1, Math.ceil(data.total / 12));
  const content = data.movies.length
    ? data.movies.map((movie) => movieCard(movie)) : [element("p", "No films match your search.")];
  byId("movies").replaceChildren(...content);
  byId("pagination").hidden = data.total === 0;
  byId("previous").disabled = data.page <= 1;
  byId("next").disabled = data.page >= pageCount;
  byId("page-status").textContent = `Page ${data.page} of ${pageCount} · ${data.total.toLocaleString()} films`;
}

async function refresh() {
  renderDashboard(await api("/api/dashboard"));
  await loadCatalogue(session.page);
}

function openAuth(register = false) {
  session.register = register;
  auth.reset();
  setAuthMode();
  byId("auth-dialog").showModal();
}

function setAuthMode() {
  const label = session.register ? "Create an account" : "Sign in";
  byId("auth-title").textContent = label;
  auth.querySelector('[type="submit"]').textContent = label;
  byId("auth-mode").textContent = session.register ? "Back to sign in" : "Create an account";
  auth.elements.password.autocomplete = session.register ? "new-password" : "current-password";
  auth.querySelector(".error").textContent = "";
}

function openPreferences() {
  const data = session.dashboard;
  if (!data) return;
  if (!data.user) {
    openAuth(true);
    return;
  }
  const choices = data.genres.map((genre) => {
    const input = element("input");
    input.type = "checkbox";
    input.name = "genre";
    input.value = genre;
    input.checked = data.selected_genres.includes(genre);
    const label = element("label");
    label.append(input, genre);
    return label;
  });
  byId("genre-options").replaceChildren(...choices);
  preferences.elements.discovery.checked = data.discovery;
  preferences.querySelector(".error").textContent = "";
  byId("preferences-dialog").showModal();
}

function openRating(movie) {
  if (!session.dashboard?.user) {
    openAuth();
    return;
  }
  session.movie = movie;
  byId("rating-title").textContent = movie.title;
  rating.elements.stars.value = movie.stars ?? "";
  rating.querySelector(".error").textContent = "";
  byId("remove-rating").hidden = !movie.stars;
  byId("rating-dialog").showModal();
}

async function submit(form, action, message) {
  const buttons = [...form.querySelectorAll("button")];
  const errorText = form.querySelector(".error");
  errorText.textContent = "";
  buttons.forEach((button) => { button.disabled = true; });
  try {
    await action();
    form.closest("dialog").close();
    showStatus(message);
    try {
      await refresh();
    } catch (error) {
      showStatus(`${message} Reload the page to refresh your picks.`);
    }
    return true;
  } catch (error) {
    errorText.textContent = error.message;
    return false;
  } finally {
    buttons.forEach((button) => { button.disabled = false; });
  }
}

byId("account-button").addEventListener("click", async () => {
  if (!session.dashboard?.user) return openAuth();
  byId("account-button").disabled = true;
  try {
    await api("/api/logout", "POST", {});
    showStatus("You signed out.");
    await refresh();
  } catch (error) {
    showStatus(error.message);
  } finally {
    byId("account-button").disabled = false;
  }
});

byId("hero-button").addEventListener("click", openPreferences);
byId("preferences-button").addEventListener("click", openPreferences);
byId("auth-mode").addEventListener("click", () => {
  session.register = !session.register;
  setAuthMode();
});
document.querySelectorAll("[data-close]").forEach((button) => {
  button.addEventListener("click", () => button.closest("dialog").close());
});

auth.addEventListener("submit", async (event) => {
  event.preventDefault();
  const register = session.register;
  const endpoint = register ? "register" : "login";
  const data = Object.fromEntries(new FormData(auth));
  const done = await submit(auth, () => api(`/api/${endpoint}`, "POST", data),
    register ? "Account created." : "You signed in.");
  if (done && register && session.dashboard?.user) openPreferences();
});
preferences.addEventListener("submit", (event) => {
  event.preventDefault();
  const data = new FormData(preferences);
  void submit(preferences, () => api("/api/preferences", "POST", {
    genres: data.getAll("genre"), discovery: preferences.elements.discovery.checked,
  }), "Preferences saved.");
});
rating.addEventListener("submit", (event) => {
  event.preventDefault();
  void submit(rating, () => api(`/api/ratings/${session.movie.id}`, "PUT", {
    stars: Number(rating.elements.stars.value),
  }), "Rating saved. Your picks have been refreshed.");
});
byId("remove-rating").addEventListener("click", () => {
  void submit(rating, () => api(`/api/ratings/${session.movie.id}`, "DELETE", {}), "Rating removed.");
});
byId("filters").addEventListener("submit", (event) => {
  event.preventDefault();
  session.filter = Object.fromEntries(new FormData(event.currentTarget));
  loadCatalogue(1).catch((error) => showStatus(error.message));
});
byId("previous").addEventListener("click", () => {
  loadCatalogue(session.page - 1).catch((error) => showStatus(error.message));
});
byId("next").addEventListener("click", () => {
  loadCatalogue(session.page + 1).catch((error) => showStatus(error.message));
});

refresh().catch((error) => showStatus(error.message));
