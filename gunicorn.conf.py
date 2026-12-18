# Two sync workers let another request progress during a slow opinion.
# Keep the watchdog above the 60-second application deadline.
workers = 2
timeout = 90


def on_starting(server):
    server.log.info("LawAI Gunicorn timeout=%ss workers=%s",
                    server.cfg.timeout, server.cfg.workers)
