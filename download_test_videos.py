import os
import argparse
import subprocess

VIOLENCE_URLS = [
    "https://www.youtube.com/watch?v=mSqxXiJMpZI",
    "https://www.youtube.com/watch?v=nPVGFDZSuIs",
    "https://www.youtube.com/watch?v=2wWusHvYstk",
]

NON_VIOLENCE_URLS = [
    "https://www.youtube.com/watch?v=2DiQUX11YaY",
    "https://www.youtube.com/watch?v=AdUw5RdyZxI",
]


def download(urls, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for url in urls:
        cmd = [
            "yt-dlp",
            "-f", "mp4",
            "--output", os.path.join(output_dir, "%(title)s.%(ext)s"),
            "--no-playlist",
            url,
        ]
        subprocess.run(cmd, check=True)


def main(args):
    print("downloading violence clips...")
    download(VIOLENCE_URLS, os.path.join(args.output_dir, "violence"))

    print("downloading non-violence clips...")
    download(NON_VIOLENCE_URLS, os.path.join(args.output_dir, "non_violence"))

    print("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="real_world_videos")
    args = parser.parse_args()
    main(args)
