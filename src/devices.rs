//! Audio device listing from `pw-dump` (not used on the audio thread).

use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub struct Device {
    /// PipeWire node.name (used as target.object).
    pub name: String,
    pub description: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Devices {
    pub sources: Vec<Device>,
    pub sinks: Vec<Device>,
}

/// Parse `pw-dump` JSON. Our own nodes and test nodes are skipped.
pub fn parse(json: &str) -> Devices {
    let mut d = Devices::default();
    let Ok(Value::Array(objs)) = serde_json::from_str::<Value>(json) else {
        return d;
    };
    for o in objs {
        if o["type"] != "PipeWire:Interface:Node" {
            continue;
        }
        let props = &o["info"]["props"];
        let class = props["media.class"].as_str().unwrap_or("");
        let Some(name) = props["node.name"].as_str() else {
            continue;
        };
        if name.starts_with("safyre_voice") || name.starts_with("sv_") {
            continue;
        }
        let description = props["node.description"]
            .as_str()
            .or(props["node.nick"].as_str())
            .unwrap_or(name)
            .to_string();
        let dev = Device {
            name: name.to_string(),
            description,
        };
        match class {
            "Audio/Source" | "Audio/Source/Virtual" | "Audio/Duplex" => d.sources.push(dev),
            "Audio/Sink" => d.sinks.push(dev),
            _ => {}
        }
    }
    d
}

pub fn list() -> Devices {
    let mut d = match std::process::Command::new("pw-dump").output() {
        Ok(o) if o.status.success() => parse(&String::from_utf8_lossy(&o.stdout)),
        _ => Devices::default(),
    };
    add_bt_mics(&mut d, &crate::bt::cards());
    d
}

/// Bluetooth headsets in their music profile have no microphone node yet:
/// offer the microphone anyway (choosing it switches the profile, see
/// `bt::BtMic`).
fn add_bt_mics(d: &mut Devices, cards: &[crate::bt::Card]) {
    for c in cards {
        let listed = d
            .sources
            .iter()
            .any(|s| crate::bt::address_of(&s.name).as_deref() == Some(c.address.as_str()));
        if !listed && c.mic_profile().is_some() {
            d.sources.push(Device {
                name: c.mic_node(),
                description: format!("{} (headset microphone)", c.description),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sources_and_sinks_and_skips_ours() {
        let j = r#"[
          {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","node.name":"mic","node.description":"Built-in Mic"}}},
          {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Sink","node.name":"spk","node.nick":"Speakers"}}},
          {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","node.name":"safyre_voice"}}},
          {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Stream/Input/Audio","node.name":"app"}}},
          {"type":"PipeWire:Interface:Port","info":{}}
        ]"#;
        let d = parse(j);
        assert_eq!(
            d.sources,
            vec![Device {
                name: "mic".into(),
                description: "Built-in Mic".into()
            }]
        );
        assert_eq!(d.sinks[0].description, "Speakers");
        assert_eq!(parse("garbage"), Devices::default());
    }

    #[test]
    fn offers_mic_of_bluetooth_headset_in_music_profile() {
        let card = |active: &str| crate::bt::Card {
            name: "bluez_card.30_7A_D2_74_72_08".into(),
            address: "30:7A:D2:74:72:08".into(),
            description: "AirPods Pro".into(),
            active: active.into(),
            profiles: vec![
                crate::bt::Profile {
                    name: "a2dp-sink".into(),
                    sources: 0,
                    priority: 18,
                    available: true,
                },
                crate::bt::Profile {
                    name: "headset-head-unit".into(),
                    sources: 1,
                    priority: 30,
                    available: true,
                },
            ],
        };
        let mut d = Devices::default();
        add_bt_mics(&mut d, &[card("a2dp-sink")]);
        assert_eq!(d.sources[0].name, "bluez_input.30:7A:D2:74:72:08");
        assert_eq!(d.sources[0].description, "AirPods Pro (headset microphone)");
        // already listed (or on the headset profile): not twice
        add_bt_mics(&mut d, &[card("a2dp-sink")]);
        assert_eq!(d.sources.len(), 1);
        let mut d = Devices::default();
        add_bt_mics(&mut d, &[card("headset-head-unit")]);
        assert!(d.sources.is_empty());
    }
}
