// extflow98_import.h - Settings > External Flow Model > Import Flow Model: copies a compiled Core ML flow model into the
// app's own storage, from what the user picks in Files:
//   - a compiled model folder (*.mlmodelc),
//   - a folder that contains such folders (searched recursively),
//   - a ZIP archive (.zip, or an app package .ipa, which is a ZIP) that contains them.
// Only ONE model is accepted: the folder must hold exactly the expected files, each with its expected size and md5
// (extflow98_import.cpp kModel). Among several models, the first (by path) whose metadata.json declares the extflow98.h
// contract (inputs "image_base" and "image", output "offsets") and whose files match is imported. Archive entries that
// would leave the destination ("..", absolute paths) are refused. Nothing is executed or loaded here.
#pragma once
#include <string>
#include <vector>

namespace mfm98 {

// the model names (folder names) of the candidates in src that declare the contract, in the order import would try them
bool list_flow_models98(const std::string &src, std::vector<std::string> &names, std::string *why);

// imports into dst_dir (created if needed; every earlier *.mlmodelc in it is removed first, so it holds exactly one).
// *name = the imported folder's name. The new copy is written and md5-verified beside the old model first; False + *why:
// dst_dir unchanged (only a failing final rename can leave it without a model).
bool import_flow_model98(const std::string &src, const std::string &dst_dir, std::string *name, std::string *why);

// true if model_dir (a *.mlmodelc folder) holds exactly the expected files (size + md5)
bool verify_flow_model98(const std::string &model_dir, std::string *why);

// removes every *.mlmodelc in dst_dir
void remove_flow_models98(const std::string &dst_dir);

// the single *.mlmodelc folder directly in dir ("" if none or several)
std::string find_flow_model98(const std::string &dir);

}  // namespace mfm98
