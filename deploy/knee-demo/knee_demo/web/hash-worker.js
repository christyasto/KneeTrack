self.onmessage = async event => {
  try {
    const buffer = await event.data.arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", buffer);
    const hash = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
    self.postMessage({hash});
  } catch {
    self.postMessage({error: "The original file could not be hashed. Keep the page open and try again."});
  }
};

