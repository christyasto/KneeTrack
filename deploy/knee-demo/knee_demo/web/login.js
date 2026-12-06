const form = document.querySelector("#login-form");
form.addEventListener("submit", async event => {
  event.preventDefault();
  const button = document.querySelector("#sign-in"), error = document.querySelector("#login-error");
  error.textContent = ""; button.disabled = true;
  try {
    const response = await fetch("/auth/login", {
      method: "POST", credentials: "same-origin",
      headers: {"Content-Type": "application/json", "X-CSRF-Token": document.querySelector("#login-csrf").value},
      body: JSON.stringify({username: document.querySelector("#username").value, password: document.querySelector("#password").value})
    });
    const body = await response.json().catch(() => null);
    if (!response.ok) {
      const wait = response.headers.get("Retry-After");
      throw new Error((body?.error?.message || "Sign-in could not complete.") + (wait ? " Try after " + wait + " seconds." : ""));
    }
    const previous = sessionStorage.getItem("knee:return_to");
    sessionStorage.removeItem("knee:return_to");
    location.replace(previous && /^\/(sessions|patients)\/[a-f0-9-]{36}$|^\/(monitoring|drift-scenarios)$/.test(previous) ? previous : "/");
  } catch (exception) {
    document.querySelector("#password").value = "";
    error.textContent = exception.message || "Connection unavailable. Refresh the sign-in page and try again.";
    error.focus();
  } finally { button.disabled = false; }
});

