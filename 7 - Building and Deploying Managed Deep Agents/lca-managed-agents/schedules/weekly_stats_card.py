from managed_deepagents import define_schedule

schedule = define_schedule(
    cron="0 9 * * 1",  # Or set ~15 mins from now if you want to watch it fire live!
    timezone="America/Sao_Paulo",  # Change if your local timezone differs
    prompt=(
        "Call get_weekly_metrics to get this week's Metro Motors numbers and the change from last week. "
        "Make a social-card from those numbers and name the design weekly-stats."
    ),
)