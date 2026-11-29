import argparse
import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def set_version(new_version: str, rc_number=None) -> None:

    version_file = os.path.join("VERSION.txt")

    if new_version[0] == "v":
        new_version = new_version[1:]

    if rc_number:
        new_version = f"{new_version}-rc{rc_number}"

    with open(version_file, "w") as ver_file:
        ver_file.write(new_version)
        ver_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--version", type=str, help="New Version String")

    args = parser.parse_args()
    if args.version is None:
        logger.error("Error: Missing Argument! Try again.")

    logger.info(f"Version string: {args.version}")
    set_version(args.version)
