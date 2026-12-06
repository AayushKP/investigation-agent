import logging

from repo_investigation.agent import RepositoryAgent
from repo_investigation.logging_config import setup_logging


def main():
    setup_logging()

    logger = logging.getLogger(__name__)

    print("\n========== AI DEVELOPER AGENT ==========")

    try:
        agent = RepositoryAgent(repo_path="workspace/sample-project")

        task = input("\nWhat should I investigate? ")

        result = agent.run(task)

        print("\n========== INVESTIGATION REPORT ==========")
        print(result)

    except KeyboardInterrupt:
        logger.warning("Agent execution interrupted by user")
        print("\nExecution interrupted.")

    except Exception:
        logger.exception("Application execution failed")
        print("\nAgent failed. Check logs/agent.log for the full error.")


if __name__ == "__main__":
    main()
