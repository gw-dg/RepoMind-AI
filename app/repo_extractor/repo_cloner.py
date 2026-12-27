import subprocess
import os
import shutil

def clone_repo(github_url: str, clone_path: str):
    repo_name = github_url.strip().rstrip("/").split("/")[-1].removesuffix(".git")
    repo_path = os.path.join(clone_path, repo_name)

    if os.path.exists(repo_path):
        shutil.rmtree(repo_path)

    subprocess.run(["git","clone", "--depth","1", github_url, repo_path],check=True)

    return repo_path