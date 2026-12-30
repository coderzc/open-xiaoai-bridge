(send => {
    function request(path, body, secret = "") {
        const legacy = typeof secret === "string";
        const raw = send(path, body, legacy ? secret : "", legacy ? "{}" : JSON.stringify(secret));
        if (raw == null) throw new Error("HTTP request failed");
        return JSON.parse(raw);
    }
    return Object.freeze({
        get: (path, secret) => request(path, "", secret),
        post: (path, data, secret) => request(path, JSON.stringify(data ?? null), secret)
    });
})
