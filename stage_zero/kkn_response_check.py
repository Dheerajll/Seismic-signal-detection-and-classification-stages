from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree as ET

params = {
    "net": "NK",
    "sta": "KKN",
    "loc": "*",
    "cha": "BH?",
    "level": "response",
    "format": "xml",
}

url = (
    "https://service.earthscope.org/fdsnws/station/1/query?"
    + urlencode(params)
)
output = Path("response/kkn_all_response_epochs.xml")
output.parent.mkdir(parents=True, exist_ok=True)

with urlopen(url, timeout=60) as response:
    data = response.read()
    print(f"HTTP {response.status}; downloaded {len(data)} bytes")

if not data:
    print("The service returned an empty response.")
    raise SystemExit(0)

output.write_bytes(data)
print(f"Saved: {output}")

root = ET.fromstring(data)

def name(element):
    return element.tag.rsplit("}", 1)[-1]

def children(element, wanted):
    return [child for child in element if name(child) == wanted]

count = 0
for network in children(root, "Network"):
    for station in children(network, "Station"):
        for channel in children(station, "Channel"):
            count += 1
            sample_rate = next(
                (
                    (item.text or "").strip()
                    for item in channel
                    if name(item) == "SampleRate"
                ),
                "not listed",
            )
            response_present = any(
                name(item) == "Response" for item in channel
            )
            print(
                f"{network.attrib.get('code', '?')}."
                f"{station.attrib.get('code', '?')}."
                f"{channel.attrib.get('locationCode', '')}."
                f"{channel.attrib.get('code', '?')} | "
                f"start={channel.attrib.get('startDate', '?')} | "
                f"end={channel.attrib.get('endDate', 'open')} | "
                f"sample_rate={sample_rate} | "
                f"response_present={response_present}"
            )

print(f"Channel entries: {count}")