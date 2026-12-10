//! Bluetooth headset microphones (AirPods and the like).
//!
//! A headset in its music profile (A2DP) has no microphone node. When the
//! chosen input is a Bluetooth microphone, [`BtMic::track`] switches the
//! card to its best microphone (headset / HFP) profile with `pactl` and
//! [`BtMic`] puts the previous profile back when the input changes or on
//! drop, unless someone changed the profile in between. Control thread
//! only: it runs subprocesses and may wait up to [`NODE_WAIT`].

use serde_json::Value;
use std::process::Command;
use std::time::{Duration, Instant};

/// How long `track` waits for the microphone node after a profile switch.
pub const NODE_WAIT: Duration = Duration::from_secs(3);

#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub name: String,
    pub sources: u64,
    pub priority: u64,
    pub available: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    /// pactl card name (`bluez_card.30_7A_…`).
    pub name: String,
    /// `AA:BB:CC:DD:EE:FF`.
    pub address: String,
    pub description: String,
    pub active: String,
    pub profiles: Vec<Profile>,
}

impl Card {
    /// The profile to switch to for a microphone, or None when the active
    /// profile already has one (or the card has none).
    pub fn mic_profile(&self) -> Option<&str> {
        if self.active_has_mic() {
            return None;
        }
        self.profiles
            .iter()
            .filter(|p| p.available && p.sources > 0)
            .max_by_key(|p| p.priority)
            .map(|p| p.name.as_str())
    }

    fn active_has_mic(&self) -> bool {
        self.profiles
            .iter()
            .any(|p| p.name == self.active && p.sources > 0)
    }

    /// Node name of the microphone for the device list. This PipeWire
    /// names it `bluez_input.<address>` (the name saved when picked).
    pub fn mic_node(&self) -> String {
        format!("bluez_input.{}", self.address)
    }
}

/// `AA:BB:CC:DD:EE:FF` of a Bluetooth node or card name
/// (`bluez_input.30:7A:…`, `bluez_input.30_7A_….0`, `bluez_card.30_7A_…`).
pub fn address_of(name: &str) -> Option<String> {
    let rest = name
        .strip_prefix("bluez_input.")
        .or_else(|| name.strip_prefix("bluez_card."))?;
    let hex: Vec<&str> = rest.split([':', '_', '.']).take(6).collect();
    let ok = hex.len() == 6
        && hex
            .iter()
            .all(|h| h.len() == 2 && h.chars().all(|c| c.is_ascii_hexdigit()));
    ok.then(|| hex.join(":").to_ascii_uppercase())
}

/// Bluetooth cards from `pactl -f json list cards`.
pub fn parse_cards(json: &str) -> Vec<Card> {
    let Ok(Value::Array(cards)) = serde_json::from_str::<Value>(json) else {
        return vec![];
    };
    let mut out = vec![];
    for c in cards {
        let Some(name) = c["name"].as_str() else {
            continue;
        };
        let props = &c["properties"];
        let address = props["api.bluez5.address"]
            .as_str()
            .map(|a| a.to_ascii_uppercase())
            .or_else(|| address_of(name));
        let Some(address) = address else { continue };
        let profiles = c["profiles"]
            .as_object()
            .map(|m| {
                m.iter()
                    .map(|(n, p)| Profile {
                        name: n.clone(),
                        sources: p["sources"].as_u64().unwrap_or(0),
                        priority: p["priority"].as_u64().unwrap_or(0),
                        available: p["available"].as_bool().unwrap_or(true),
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.push(Card {
            name: name.to_string(),
            address,
            description: props["device.description"]
                .as_str()
                .unwrap_or(name)
                .to_string(),
            active: c["active_profile"].as_str().unwrap_or("").to_string(),
            profiles,
        });
    }
    out
}

/// Bluetooth cards right now (empty when pactl is missing or fails).
pub fn cards() -> Vec<Card> {
    match Command::new("pactl")
        .args(["-f", "json", "list", "cards"])
        .output()
    {
        Ok(o) if o.status.success() => parse_cards(&String::from_utf8_lossy(&o.stdout)),
        _ => vec![],
    }
}

fn set_profile(card: &str, profile: &str) -> Result<(), String> {
    match Command::new("pactl")
        .args(["set-card-profile", card, profile])
        .status()
    {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(format!("pactl set-card-profile {card} {profile}: {s}")),
        Err(e) => Err(format!("pactl: {e}")),
    }
}

/// A Bluetooth source node for `address` exists.
fn mic_node_present(address: &str) -> bool {
    let Ok(o) = Command::new("pactl")
        .args(["list", "short", "sources"])
        .output()
    else {
        return false;
    };
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| l.split('\t').nth(1))
        .any(|n| address_of(n).as_deref() == Some(address))
}

/// A profile switch we made and may undo.
#[derive(Debug, PartialEq)]
struct Switched {
    card: String,
    previous: String,
    ours: String,
}

/// Keeps a Bluetooth input's card on a microphone profile (see module
/// docs). One per app.
#[derive(Debug, Default)]
pub struct BtMic {
    input: Option<String>,
    switched: Option<Switched>,
}

impl BtMic {
    /// `input` is the input last passed to `track`.
    pub fn tracks(&self, input: Option<&str>) -> bool {
        self.input.as_deref() == input
    }

    /// Call before the capture stream connects to `input`, at engine start
    /// and whenever the input changes. Switches a Bluetooth input's card to
    /// a microphone profile (and waits for the node), restores the card we
    /// switched for a previous input. Errors are messages for the log; the
    /// engine still runs (on the default microphone if the node is absent).
    pub fn track(&mut self, input: Option<&str>) -> Result<(), String> {
        if self.input.as_deref() != input {
            self.restore();
            self.input = input.map(str::to_string);
        }
        let Some(addr) = input.and_then(address_of) else {
            return Ok(());
        };
        let all = cards();
        let Some(card) = all.iter().find(|c| c.address == addr) else {
            return Ok(()); // not connected: nothing to switch
        };
        let Some(profile) = card.mic_profile() else {
            return Ok(());
        };
        set_profile(&card.name, profile)?;
        // keep the profile from before our first switch on this card
        let previous = match self.switched.take() {
            Some(s) if s.card == card.name => s.previous,
            _ => card.active.clone(),
        };
        self.switched = Some(Switched {
            card: card.name.clone(),
            previous,
            ours: profile.to_string(),
        });
        eprintln!(
            "bluetooth: {} switched to {profile} for its microphone",
            card.description
        );
        let t = Instant::now();
        while !mic_node_present(&addr) {
            if t.elapsed() > NODE_WAIT {
                return Err(format!("{} microphone did not appear", card.description));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        Ok(())
    }

    /// Put back the profile from before our switch, if the card is still
    /// on the profile we chose.
    fn restore(&mut self) {
        let Some(s) = self.switched.take() else {
            return;
        };
        let still_ours = cards()
            .iter()
            .any(|c| c.name == s.card && c.active == s.ours);
        if still_ours && let Err(e) = set_profile(&s.card, &s.previous) {
            eprintln!("bluetooth: {e}");
        }
    }
}

impl Drop for BtMic {
    fn drop(&mut self) {
        self.restore();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARDS: &str = r#"[
      {"name":"alsa_card.platform-sound","active_profile":"HiFi",
       "properties":{"device.description":"Built-in"},
       "profiles":{"HiFi":{"sinks":2,"sources":1,"priority":8700,"available":true}}},
      {"name":"bluez_card.30_7A_D2_74_72_08","active_profile":"a2dp-sink-aac",
       "properties":{"api.bluez5.address":"30:7A:D2:74:72:08","device.description":"AirPods Pro"},
       "profiles":{
         "off":{"sinks":0,"sources":0,"priority":0,"available":true},
         "a2dp-sink-aac":{"sinks":1,"sources":0,"priority":18,"available":true},
         "headset-head-unit-cvsd":{"sinks":1,"sources":1,"priority":1,"available":true},
         "headset-head-unit":{"sinks":1,"sources":1,"priority":30,"available":true},
         "headset-head-unit-msbc":{"sinks":1,"sources":1,"priority":40,"available":false}}}
    ]"#;

    #[test]
    fn addresses_from_node_and_card_names() {
        let a = Some("30:7A:D2:74:72:08".to_string());
        assert_eq!(address_of("bluez_input.30:7A:D2:74:72:08"), a);
        assert_eq!(address_of("bluez_input.30_7a_D2_74_72_08.0"), a);
        assert_eq!(address_of("bluez_card.30_7A_D2_74_72_08"), a);
        assert_eq!(address_of("bluez_output.30_7A_D2_74_72_08.1"), None);
        assert_eq!(address_of("alsa_input.x"), None);
        assert_eq!(address_of("bluez_input.30:7A"), None);
    }

    #[test]
    fn a2dp_card_picks_best_available_mic_profile() {
        let c = parse_cards(CARDS);
        assert_eq!(c.len(), 1, "only Bluetooth cards");
        let bt = &c[0];
        assert_eq!(bt.address, "30:7A:D2:74:72:08");
        assert_eq!(bt.description, "AirPods Pro");
        assert_eq!(bt.mic_node(), "bluez_input.30:7A:D2:74:72:08");
        // msbc ranks higher but is unavailable
        assert_eq!(bt.mic_profile(), Some("headset-head-unit"));
    }

    #[test]
    fn headset_profile_needs_no_switch() {
        let mut c = parse_cards(CARDS).remove(0);
        c.active = "headset-head-unit-cvsd".into();
        assert_eq!(c.mic_profile(), None);
        assert!(parse_cards("garbage").is_empty());
    }

    #[test]
    fn non_bluetooth_input_does_nothing() {
        let mut m = BtMic::default();
        assert_eq!(m.track(Some("alsa_input.x")), Ok(()));
        assert_eq!(m.track(None), Ok(()));
        assert_eq!(m.switched, None);
    }
}
