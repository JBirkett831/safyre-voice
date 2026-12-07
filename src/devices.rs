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
    match std::process::Command::new("pw-dump").output() {
        Ok(o) if o.status.success() => parse(&String::from_utf8_lossy(&o.stdout)),
        _ => Devices::default(),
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
}
