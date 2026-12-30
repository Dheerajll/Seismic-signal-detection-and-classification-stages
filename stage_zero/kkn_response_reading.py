from pathlib import Path
from xml.etree import ElementTree as ET

path = Path("response/kkn_all_response_epochs.xml")
root = ET.parse(path).getroot()

def tag(element):
    return element.tag.rsplit("}", 1)[-1]

def children(element, wanted):
    return [item for item in element if tag(item) == wanted]

def child_text(element, wanted):
    found = next((item for item in element if tag(item) == wanted), None)
    if found is None:
        return "not listed"
    if list(found):
        name = next((item for item in found if tag(item) == "Name"), None)
        return (name.text or "").strip() if name is not None else "not listed"
    return (found.text or "").strip()

for network in children(root, "Network"):
    for station in children(network, "Station"):
        for channel in children(station, "Channel"):
            response = next(
                (item for item in channel if tag(item) == "Response"),
                None,
            )
            if response is None:
                print(f"{channel.attrib.get('code', '?')}: no Response element")
                continue

            sensitivity = next(
                (
                    item for item in response
                    if tag(item) == "InstrumentSensitivity"
                ),
                None,
            )
            stages = children(response, "Stage")

            print(
                f"{network.attrib.get('code', '?')}."
                f"{station.attrib.get('code', '?')}."
                f"{channel.attrib.get('locationCode', '')}."
                f"{channel.attrib.get('code', '?')}"
            )
            if sensitivity is None:
                print("  instrument sensitivity: not listed")
            else:
                print("  sensitivity:", child_text(sensitivity, "Value"))
                print("  frequency:", child_text(sensitivity, "Frequency"), "Hz")
                print("  input units:", child_text(sensitivity, "InputUnits"))
                print("  output units:", child_text(sensitivity, "OutputUnits"))
            print("  response stages:", len(stages))