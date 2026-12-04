"""Run with: python -m covermaster            (opens the window)
     or: python -m covermaster 10 6 4 4    (builds one wheel; see cli.py)"""

import sys

if len(sys.argv) > 1:
    from .cli import main

    sys.exit(main())
else:
    from .app import main

    main()
