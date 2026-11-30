//! Reads the two title manifests a dumped package can carry: `MicrosoftGame.config` (GDK titles,
//! Xbox One GDK and Series) and `AppxManifest.xml` (Xbox One ERA titles). Only the fields the
//! front end needs are read; unknown elements are ignored.

use serde::Serialize;

#[derive(Debug, Clone, Default, Serialize)]
pub struct Executable {
    pub name: String,
    /// `Scarlett`, `XboxOne` or `PC` in MicrosoftGame.config; absent for ERA titles.
    pub target_device_family: Option<String>,
    pub id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TitleManifest {
    /// "MicrosoftGame.config" or "AppxManifest.xml".
    pub kind: String,
    pub identity_name: Option<String>,
    pub publisher: Option<String>,
    pub version: Option<String>,
    pub title_id: Option<String>,
    pub executables: Vec<Executable>,
}

fn attr(node: roxmltree::Node, name: &str) -> Option<String> {
    node.attributes()
        .find(|a| a.name().eq_ignore_ascii_case(name))
        .map(|a| a.value().to_string())
}

fn is(node: &roxmltree::Node, tag: &str) -> bool {
    node.is_element() && node.tag_name().name().eq_ignore_ascii_case(tag)
}

fn clean(text: &str) -> &str {
    text.trim_start_matches('\u{feff}')
}

pub fn parse_game_config(text: &str) -> Result<TitleManifest, String> {
    let doc = roxmltree::Document::parse(clean(text)).map_err(|e| format!("MicrosoftGame.config: {e}"))?;
    let mut m = TitleManifest { kind: "MicrosoftGame.config".into(), ..Default::default() };
    for n in doc.descendants() {
        if is(&n, "Identity") {
            m.identity_name = attr(n, "Name");
            m.publisher = attr(n, "Publisher");
            m.version = attr(n, "Version");
        } else if is(&n, "TitleId") {
            m.title_id = n.text().map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
        } else if is(&n, "Executable") {
            if let Some(name) = attr(n, "Name") {
                m.executables.push(Executable {
                    name,
                    target_device_family: attr(n, "TargetDeviceFamily"),
                    id: attr(n, "Id"),
                });
            }
        }
    }
    Ok(m)
}

pub fn parse_appx_manifest(text: &str) -> Result<TitleManifest, String> {
    let doc = roxmltree::Document::parse(clean(text)).map_err(|e| format!("AppxManifest.xml: {e}"))?;
    let mut m = TitleManifest { kind: "AppxManifest.xml".into(), ..Default::default() };
    for n in doc.descendants() {
        if is(&n, "Identity") && m.identity_name.is_none() {
            m.identity_name = attr(n, "Name");
            m.publisher = attr(n, "Publisher");
            m.version = attr(n, "Version");
        } else if is(&n, "Application") {
            if let Some(name) = attr(n, "Executable") {
                m.executables.push(Executable { name, target_device_family: None, id: attr(n, "Id") });
            }
        }
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_config_fields() {
        let x = "\u{feff}<?xml version=\"1.0\"?><Game configVersion=\"1\">\
            <Identity Name=\"Studio.Title\" Publisher=\"CN=Studio\" Version=\"1.2.3.4\"/>\
            <ExecutableList><Executable Name=\"bin\\title.exe\" TargetDeviceFamily=\"Scarlett\" Id=\"Game\"/></ExecutableList>\
            <TitleId> 1234ABCD </TitleId></Game>";
        let m = parse_game_config(x).unwrap();
        assert_eq!(m.version.as_deref(), Some("1.2.3.4"));
        assert_eq!(m.title_id.as_deref(), Some("1234ABCD"));
        assert_eq!(m.executables.len(), 1);
        assert_eq!(m.executables[0].target_device_family.as_deref(), Some("Scarlett"));
    }

    #[test]
    fn appx_fields() {
        let x = "<Package xmlns=\"http://schemas.microsoft.com/appx/2010/manifest\">\
            <Identity Name=\"Era.Title\" Publisher=\"CN=X\" Version=\"1.2.3.0\"/>\
            <Applications><Application Id=\"App\" Executable=\"Title.exe\"/></Applications></Package>";
        let m = parse_appx_manifest(x).unwrap();
        assert_eq!(m.executables[0].name, "Title.exe");
        assert_eq!(m.identity_name.as_deref(), Some("Era.Title"));
    }
}
