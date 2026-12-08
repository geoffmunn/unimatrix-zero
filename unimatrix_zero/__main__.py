"""Run with: python -m unimatrix_zero            (opens the window)
     or: python -m unimatrix_zero 10 6 4 4    (builds one wheel; see cli.py)"""

import sys

if len(sys.argv) > 1:
    from .cli import main

    sys.exit(main())
else:
    from .app import main

    main()
