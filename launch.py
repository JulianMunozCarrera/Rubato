"""Where the packed Mac app starts. When you run the code yourself, use  python -m rubato.app"""

import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["--learn"]:
        from rubato.songs import main
        sys.argv = ["rubato"] + sys.argv[2:]
    else:
        from rubato.app import main
    main()
