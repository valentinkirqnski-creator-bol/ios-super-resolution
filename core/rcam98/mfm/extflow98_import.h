// extflow98_import.h - Settings > External Flow Model > Import Flow Model: copies a compiled Core ML flow model into the
// app's own storage, from what the user picks in Files:
//   - a compiled model folder (*.mlmodelc),
//   - a folder that contains such folders (searched recursively),
//   - a ZIP archive (.zip, or an app package .ipa, which is a ZIP) that contains them.
// Several models: the first (by path) whose metadata.json declares the extflow98.h contract (inputs "image_base" and
// "image", output "offsets"). Archive entries that would leave the destination ("..", absolute paths) are refused.
// Nothing is executed or loaded here; the app then loads the copy with Core ML and checks the shapes.
#pragma once
#include <string>
#include <vector>

namespace mfm98 {

// the model names (folder names) of the candidates in src that declare the contract, in the order import would try them
bool list_flow_models98(const std::string &src, std::vector<std::string> &names, std::string *why);

// imports into dst_dir (created if needed; every earlier *.mlmodelc in it is removed first, so it holds exactly one).
// *name = the imported folder's name (e.g. "Flow.mlmodelc"). False + *why: nothing changed in dst_dir... except when the
// copy itself fails half-way, then dst_dir is left without a model.
bool import_flow_model98(const std::string &src, const std::string &dst_dir, std::string *name, std::string *why);

// removes every *.mlmodelc in dst_dir
void remove_flow_models98(const std::string &dst_dir);

// the single *.mlmodelc folder directly in dir ("" if none or several)
std::string find_flow_model98(const std::string &dir);

}  // namespace mfm98
