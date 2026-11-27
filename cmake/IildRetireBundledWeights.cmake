# Retire only verified weights from historical iiLocalDiffusion bundles.
if(NOT DEFINED IILD_RETIRE_DATA_DIR)
    set(IILD_RETIRE_DATA_DIR "share")
endif()
set(iild_retire_root "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/${IILD_RETIRE_DATA_DIR}/iiLocalDiffusion/resources")
if(NOT IS_DIRECTORY "${iild_retire_root}" OR IS_SYMLINK "${iild_retire_root}")
    return()
endif()
set(iild_retired_weights
    "(negative_v2 Color_Balance_Calibration_0.8).safetensors|e431a7bbddedbf15d511bd11e6692a7c8196a5361925428d200a86bda3c4ac6f"
    "NDXL.safetensors|34775d5ebe6e88615d5453c69a90c1091b1c08e56173fcbbe8a0d1512c0674ec"
    "embeddings/NegativeDynamics-neg.safetensors|7a8fea13455f3ecc216f81ba6d079aaac7028bb3ed83cadd3a9f39f635096740"
    "negativeXL_D.safetensors|fff5d51ab6558d2bf0b77f805c67af855116718284f24877fbf26200e52fd5f5"
    "embeddings/negative_hand-neg.safetensors|37de62682ec9d72de905dac1e9d5657e37d9e781667db1520cd01f000e47cc8b"
    "negdetface-neg.safetensors|37a15e4fd50ed8b20133289a31bd36fbbd2497ee26c9a44d2f00dd3ac872dc34"
    "embeddings/realisticvision-negative-embedding.safetensors|6577a67154e69892201e8f57d3ad2f4297473c1cdb18be6efcb94de75bbf5912"
    "vae/qwen-image/vae/diffusion_pytorch_model.safetensors|0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344"
    "vae/sdxl/diffusion_pytorch_model.safetensors|1598f3d24932bcfe6634e8b618ea1e30ab1d57f5aad13a6d2de446d2199f2341"
    "vae/flux1/diffusion_pytorch_model.safetensors|f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"
    "vae/flux2/vae/diffusion_pytorch_model.safetensors|ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04"
    "vae/wan/diffusion_pytorch_model.safetensors|2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"
    "text_encoders/qwen3vl_4b_bf16.safetensors|36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34"
    "text_encoders/anima_qwen3_0_6b_base.safetensors|cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
    "text_encoders/moss_qwen35_int8_convrot.safetensors|32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a"
    "depth-estimators/depth-anything-v2-small/model.safetensors|3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"
    "depth-estimators/depth-anything-v2-large/model.safetensors|4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9"
    "models/krea2_turbo_fp8_scaled.safetensors|eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1"
    "models/krea2-depth-control-lora.safetensors|fb80547ed79b47c1e3fea7bb9d36297e3917b2115fab6700ca1501350f9f483c"
    "models/krea2-turbo-openpose-controlnet.safetensors|0ddc3aafce4abdf7af3309b2f00c1bacdf15df1f2b4fb7adc9ff71795da90ecf"
    "models/flux1-instantx-canny/diffusion_pytorch_model.safetensors|55b8b2c5f8aeca6d833e70af24585b44e26a6cd25d3076471272b61dbbef6e83"
    "models/flux1-schnell-fp8.safetensors|ead426278b49030e9da5df862994f25ce94ab2ee4df38b556ddddb3db093bf72"
    "models/moss_image_sft_bf16.safetensors|f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f"
    "models/moss_image_color_depth_control.safetensors|e5c0c3efd05e4269207a39de6005798f14c90c6687c89c54eaffe4b76c43a763"
    "text_encoders/flux1_clip_l.safetensors|660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd"
    "text_encoders/flux1_t5xxl_fp8_scaled.safetensors|a498f0485dc9536735258018417c3fd7758dc3bccc0a645feaa472b34955557a"
    "addDetailAesthetic_v20_32.safetensors|0444f6834d0f7a2fe32236408828939663b8c6345543c2676be7321c89b08ac6"
)
# A digest match is required before removal; links and edited files are retained.
function(iild_retire_bundled_weight iild_retire_root iild_relative iild_expected)
    if(IS_ABSOLUTE "${iild_relative}" OR iild_relative MATCHES "(^|/)\\.\\.(/|$)")
        message(FATAL_ERROR "Invalid retired resource path")
    endif()
    set(iild_path "${iild_retire_root}/${iild_relative}")
    if(NOT EXISTS "${iild_path}" OR IS_DIRECTORY "${iild_path}" OR IS_SYMLINK "${iild_path}")
        return()
    endif()
    # Do not follow a caller-owned symlinked directory while retiring old files.
    get_filename_component(iild_parent "${iild_path}" DIRECTORY)
    while(NOT iild_parent STREQUAL iild_retire_root)
        if(IS_SYMLINK "${iild_parent}")
            return()
        endif()
        get_filename_component(iild_parent "${iild_parent}" DIRECTORY)
    endwhile()
    file(SHA256 "${iild_path}" iild_actual)
    if(iild_actual STREQUAL iild_expected)
        file(REMOVE "${iild_path}")
        message(STATUS "Removed retired bundled weight: ${iild_relative}")
    else()
        message(WARNING "Preserving modified resource: ${iild_path}")
    endif()
endfunction()

foreach(iild_entry IN LISTS iild_retired_weights)
    string(REPLACE "|" ";" iild_parts "${iild_entry}")
    list(GET iild_parts 0 iild_relative)
    list(GET iild_parts 1 iild_expected)
    iild_retire_bundled_weight("${iild_retire_root}" "${iild_relative}" "${iild_expected}")
endforeach()
