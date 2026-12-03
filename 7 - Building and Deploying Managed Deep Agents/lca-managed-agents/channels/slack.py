from managed_deepagents import channels

channel = channels.slack(
    name="Metro Motors Studio",
    description="On-brand graphics designer for Metro Motors econoboxes.",
    background_color="#0D1B63",
    trigger_mode="thread",
)