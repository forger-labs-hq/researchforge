"""`researchforge audit`: can this folder's local score be trusted?

Read-only checks on a folder, with or without a ResearchForge project in it: the
split code (does a held-out answer stay on the training side?), local against
leaderboard scores, what is known about noise, and whether the agent could edit
what decides the score. Each check reports what it found and how it knows, and
the report ends with a verdict on the local score: trusted, not trusted, or unknown.
"""
