Wayfinder service: upload a floorplan PDF, fix what the parser missed, publish it

START
  1. Install Python 3.10 or newer and the Tesseract OCR program (so that "tesseract" runs in a terminal).
  2. In this folder:   pip install -r requirements.txt
  3.                   python server.py
  4. Open http://localhost:8000

USE
  Home page      Add a building (name + PDF, one floor per page). Parsing runs in the background,
                 one to three minutes a page; progress shows per page. Search finds published rooms.
  Review and fix The editor. Each floor lists what to fix. Tools:
                   Select       click a space, type its room number, choose what it is
                   Add door     click on each side of a wall to open a way through
                   Close a way  click on each side of an opening to block it
                   Link floors  click a stairwell or elevator, open the next floor, click it there
                   Set scale    click two points, give the real distance; that floor is parsed again
                 Changes are saved as you make them. Press Rebuild to apply them (seconds to a minute).
                 "Try routes" opens the draft in the navigation page. "Publish" makes it live.
  Navigation     http://localhost:8000/view/ shows every published building.

WHERE THINGS ARE
  server.py            the web service, the background worker, and every /api/ route
  db.py                the database tables (buildings, floors, edits, jobs, versions, spaces, doors, shafts)
  parse_floorplan.py   reads one PDF page: walls, doors, rooms, labels
  run_floor.py         runs the parser on one page; works out or corrects the scale
  build_building.py    joins floors, applies your corrections, links stairs and elevators
  web/home.html        buildings list, upload, room search
  web/editor.html      the review editor
  web/viewer.html      the navigation page
  data/                made on first start: wayfinder.db, and buildings/<id>/ with the PDF, the parser's
                       output (floors/), the draft (out/), published versions (published/) and logs (logs/)

IF A BUILDING FAILS TO PARSE
  The building's card says why. Click a red page number to read the parser's full log for that page.
  "Tesseract OCR can't be found": install Tesseract, or if it is installed, tell the service where it is
  before starting it. In PowerShell:
      $env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
      python server.py
  The service also looks in the usual Windows install folders by itself.

GOOD TO KNOW
  - Corrections are stored in the "edits" table, apart from the parser's output, as points on the PDF page.
    Parsing a page again, even at a new scale, keeps them.
  - Stopping the service (Ctrl+C) stops any parsing. Start it again and it carries on where it stopped.
  - To use Postgres or Supabase instead of the local file, set DATABASE_URL before starting, e.g.
      postgresql+psycopg://user:password@host:5432/wayfinder     (and  pip install "psycopg[binary]")
    The tables are created on first start. Uploaded files stay in data/ either way.
  - Anyone who can open the page can upload, edit and publish. Add logins before putting it on the internet.
  - The scripts still work by hand:  python run_floor.py PDF PAGE SCALE NAME, then python build_building.py PREFIX "Name"
