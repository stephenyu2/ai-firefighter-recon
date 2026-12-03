# The Recon Replay console (webapp/): static files only, served by nginx as a non-root user on port 8080.
# Build from the repo root:  docker build -f docker/webapp/Dockerfile -t recon-webapp .
# The page reads the saved pipeline output in data.js and frames/; it calls no model server.
FROM nginxinc/nginx-unprivileged:1.28.0-alpine

COPY --chmod=0644 webapp/index.html webapp/styles.css webapp/app.js webapp/data.js webapp/tool_calls.js \
     /usr/share/nginx/html/
COPY webapp/frames/ /usr/share/nginx/html/frames/

EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/"]
