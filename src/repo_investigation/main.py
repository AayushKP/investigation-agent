from repo_investigation.tools import RepositoryTools


def main():
    repo = RepositoryTools("workspace/sample-project")

    print("Repository files:")
    print(repo.list_files())

    print("\nApplication source:")
    print(repo.read_file("app.py"))


if __name__ == "__main__":
    main()
