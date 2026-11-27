include_guard(GLOBAL)

# Model resources are caller-owned inputs.  Retain this entry point for existing
# build consumers, but never copy model files or discover assets by extension.
function(iild_install_resources source destination)
endfunction()
