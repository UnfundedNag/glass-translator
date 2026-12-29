import glob,re
for f in sorted(glob.glob("app/build/test-results/testDebugUnitTest/*.xml")):
    s=open(f).read()
    print(re.search(r'name="([^"]+)" tests="(\d+)" skipped="(\d+)" failures="(\d+)" errors="(\d+)"',s).groups(), re.search(r'time="([0-9.]+)"',s).group(1)+"s")
    for m in re.findall(r'<failure message="([^"]*)',s): print("  FAIL",m[:500])
