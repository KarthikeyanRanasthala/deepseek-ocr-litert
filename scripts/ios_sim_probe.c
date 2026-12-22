/* Minimal iOS Simulator probe linking stock CLiteRTLM.xcframework (v0.21.0)
 * Tests unmodified LiteRT-LM engine creation & multimodal image-to-SVG inference
 * inside Xcode iOS 27.3 Simulator (`xcrun simctl spawn`).
 */
#include <CLiteRTLM/CLiteRTLM.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static double now_sec(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static double phys_footprint_gb(void) {
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
    return (double)info.phys_footprint / (1024.0 * 1024.0 * 1024.0);
  }
  return -1.0;
}

int main(int argc, char** argv) {
  if (argc < 6) {
    fprintf(stderr, "Usage: %s <model.litertlm> <image_2048.png> <dec_be> <vis_be> <cache_dir> [max_out]\n", argv[0]);
    return 2;
  }
  const char* model_path = argv[1];
  const char* img_path = argv[2];
  const char* dec_be = argv[3];
  const char* vis_be = argv[4];
  const char* cache_dir = argv[5];
  int max_out = (argc >= 7) ? atoi(argv[6]) : 512;

  int maj = 0, min = 0, pat = 0;
  litert_lm_get_api_version(&maj, &min, &pat);
  printf("CLiteRTLM C API version: %d.%d.%d | dec_be=%s vis_be=%s\n", maj, min, pat, dec_be, vis_be);
  fflush(stdout);

  double t0 = now_sec();
  LiteRtLmEngineSettings* settings = NULL;
  LiteRtLmStatusCode st = litert_lm_engine_settings_create(
      model_path, dec_be, (strcmp(vis_be, "none") == 0 ? NULL : vis_be), NULL, &settings);
  if (st != kLiteRtLmStatusOk || !settings) {
    fprintf(stderr, "FAIL litert_lm_engine_settings_create status=%d\n", (int)st);
    return 10;
  }
  litert_lm_engine_settings_set_max_num_tokens(settings, 8192);
  litert_lm_engine_settings_set_max_num_images(settings, 1);
  litert_lm_engine_settings_set_cache_dir(settings, cache_dir);
  litert_lm_engine_settings_enable_benchmark(settings);
  if (strcmp(dec_be, "cpu") == 0) {
    litert_lm_engine_settings_set_num_threads(settings, 6);
  }

  LiteRtLmEngine* engine = NULL;
  st = litert_lm_engine_create(settings, &engine);
  double t_init = now_sec() - t0;
  litert_lm_engine_settings_delete(settings);
  if (st != kLiteRtLmStatusOk || !engine) {
    const char* err = litert_lm_get_last_error_message();
    fprintf(stderr, "FAIL litert_lm_engine_create status=%d elapsed=%.2fs phys=%.3fGB err=%s\n",
            (int)st, t_init, phys_footprint_gb(), err ? err : "(null)");
    return 11;
  }
  printf("OK engine_create in %.3fs | phys_footprint=%.3f GB\n", t_init, phys_footprint_gb());
  fflush(stdout);

  LiteRtLmConversationConfig* conv_cfg = NULL;
  litert_lm_conversation_config_create(&conv_cfg);
  LiteRtLmConversation* conv = NULL;
  st = litert_lm_conversation_create(engine, conv_cfg, &conv);
  litert_lm_conversation_config_delete(conv_cfg);
  if (st != kLiteRtLmStatusOk || !conv) {
    const char* err = litert_lm_get_last_error_message();
    fprintf(stderr, "FAIL litert_lm_conversation_create status=%d err=%s\n",
            (int)st, err ? err : "(null)");
    litert_lm_engine_delete(engine);
    return 12;
  }

  LiteRtLmConversationOptionalArgs* opt = NULL;
  litert_lm_conversation_optional_args_create(&opt);
  litert_lm_conversation_optional_args_set_max_output_tokens(opt, max_out);

  char msg_json[4096];
  snprintf(msg_json, sizeof(msg_json),
           "{\"role\":\"user\",\"content\":["
           "{\"type\":\"image\",\"path\":\"%s\"},"
           "{\"type\":\"text\",\"text\":\"<image_soft_token> SVG:\"}"
           "]}",
           img_path);

  double t_gen0 = now_sec();
  LiteRtLmJsonResponse* resp = NULL;
  st = litert_lm_conversation_send_message(conv, msg_json, "{}", opt, &resp);
  double t_gen = now_sec() - t_gen0;
  litert_lm_conversation_optional_args_delete(opt);

  if (st != kLiteRtLmStatusOk || !resp) {
    const char* err = litert_lm_get_last_error_message();
    fprintf(stderr, "FAIL litert_lm_conversation_send_message status=%d elapsed=%.2fs phys=%.3fGB err=%s\n",
            (int)st, t_gen, phys_footprint_gb(), err ? err : "(null)");
    litert_lm_conversation_delete(conv);
    litert_lm_engine_delete(engine);
    return 13;
  }

  const char* resp_str = NULL;
  litert_lm_json_response_get_string(resp, &resp_str);
  printf("OK send_message in %.3fs | phys_footprint=%.3f GB | resp_len=%zu\n",
         t_gen, phys_footprint_gb(), resp_str ? strlen(resp_str) : 0);
  if (resp_str) {
    printf("RESPONSE_FULL:\n%s\nEND_RESPONSE_FULL\n", resp_str);
  }

  LiteRtLmBenchmarkInfo* binfo = NULL;
  if (litert_lm_conversation_get_benchmark_info(conv, &binfo) == kLiteRtLmStatusOk && binfo) {
    double ttft = 0.0, pre_tps = 0.0, dec_tps = 0.0;
    size_t n_pre = 0, n_dec = 0, pre_tok = 0, dec_tok = 0;
    litert_lm_benchmark_info_get_time_to_first_token(binfo, &ttft);
    litert_lm_benchmark_info_get_num_prefill_turns(binfo, &n_pre);
    litert_lm_benchmark_info_get_num_decode_turns(binfo, &n_dec);
    if (n_pre > 0) {
      litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(binfo, n_pre - 1, &pre_tps);
      litert_lm_benchmark_info_get_prefill_token_count_at(binfo, n_pre - 1, &pre_tok);
    }
    if (n_dec > 0) {
      litert_lm_benchmark_info_get_decode_tokens_per_sec_at(binfo, n_dec - 1, &dec_tps);
      litert_lm_benchmark_info_get_decode_token_count_at(binfo, n_dec - 1, &dec_tok);
    }
    printf("BENCHMARK: dec_ttft=%.3fs prefill=%zu tok (%.1f t/s) decode=%zu tok (%.2f t/s)\n",
           ttft, pre_tok, pre_tps, dec_tok, dec_tps);
    litert_lm_benchmark_info_delete(binfo);
  }

  litert_lm_json_response_delete(resp);
  litert_lm_conversation_delete(conv);
  litert_lm_engine_delete(engine);
  return 0;
}
